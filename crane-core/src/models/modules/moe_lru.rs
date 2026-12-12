// SPDX-License-Identifier: MIT

//! Bounded fast-device LRU cache for cold `MoE` experts plus a prefetch planner.
//!
//! [`MoePlacementPolicy`](super::moe_placement::MoePlacementPolicy) and
//! [`ExpertResidency`](super::moe_residency::ExpertResidency) decide *which*
//! experts stay resident at load time. This module covers the runtime half of
//! that story: a small fast-device cache for experts that are otherwise cold,
//! with least-recently-used eviction, and a planner that ranks likely
//! next-layer experts from routing so they can be uploaded ahead of the layer
//! that needs them.
//!
//! The cache is deliberately device-agnostic: it tracks *which* expert ids are
//! resident and when they were last used, and reports its decisions
//! ([`CacheAccess::Miss`] carries the evicted victim; [`PrefetchPlan`] lists
//! candidates) instead of performing a real `upload_qtensor`. A dispatcher
//! consumes those decisions and attaches the actual tensor bytes, so no expert
//! math or existing dispatch path changes — only where bytes live is affected,
//! leaving greedy output untouched.

use std::collections::HashMap;

use anyhow::{Result, ensure};

/// Number of fast-device slots for cold experts. `0` disables the cache
/// (every routed expert takes the offload/CPU path).
pub const LRU_SLOTS_ENV: &str = "CRANE_MOE_LRU_SLOTS";
/// Batch size at/above which prefetch and hot-resident dispatch are enabled.
/// Below it the small-batch decode path stays CPU-batched.
pub const PREFETCH_BATCH_ENV: &str = "CRANE_MOE_PREFETCH_BATCH";
/// Default batch threshold: decode is a few tokens, prefill is hundreds.
pub const DEFAULT_PREFETCH_BATCH: usize = 32;

/// Pure parser for a slot/batch budget (`None` on empty or non-numeric input),
/// kept separate from the env read so it can be unit-tested without mutating
/// process-wide environment.
#[must_use]
pub fn parse_budget(value: &str) -> Option<usize> {
    value.trim().parse::<usize>().ok()
}

/// Read the optional `CRANE_MOE_LRU_SLOTS` override.
#[must_use]
pub fn lru_slots_from_env() -> Option<usize> {
    std::env::var(LRU_SLOTS_ENV)
        .ok()
        .and_then(|value| parse_budget(&value))
}

/// Read the optional `CRANE_MOE_PREFETCH_BATCH` override.
#[must_use]
pub fn prefetch_batch_from_env() -> Option<usize> {
    std::env::var(PREFETCH_BATCH_ENV)
        .ok()
        .and_then(|value| parse_budget(&value))
}

/// Outcome of a demand access to an expert in the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheAccess {
    /// Expert was already resident; recency was refreshed, no upload needed.
    Hit,
    /// Expert was not resident.
    Miss {
        /// `false` only when capacity is zero (the expert cannot be cached).
        stored: bool,
        /// LRU victim whose slot was recycled, if the cache was full.
        evicted: Option<u32>,
    },
}

/// A bounded LRU cache of expert ids on the fast device.
///
/// Only identities and recency are tracked — byte payloads stay in the
/// dispatcher. `capacity` is a slot count; [`Self::with_byte_budget`] derives it
/// from a VRAM budget and a uniform per-expert byte size.
#[derive(Debug, Clone)]
pub struct ExpertLruCache {
    capacity: usize,
    clock: u64,
    last_use: HashMap<u32, u64>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl ExpertLruCache {
    /// Cache with room for `capacity` distinct experts. Zero capacity means no
    /// caching: every demand access is a non-stored miss.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            clock: 0,
            last_use: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Derive the slot count from a byte budget and a uniform expert size.
    /// A zero/uniform-too-large expert size yields zero capacity (no caching).
    #[must_use]
    pub fn with_byte_budget(max_bytes: usize, bytes_per_expert: usize) -> Self {
        let capacity = if bytes_per_expert == 0 {
            0
        } else {
            max_bytes / bytes_per_expert
        };
        Self::new(capacity)
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.last_use.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.last_use.is_empty()
    }

    #[must_use]
    pub fn free_slots(&self) -> usize {
        self.capacity.saturating_sub(self.len())
    }

    #[must_use]
    pub fn contains(&self, expert: u32) -> bool {
        self.last_use.contains_key(&expert)
    }

    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses
    }

    #[must_use]
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Fraction of demand accesses that were hits, or `0.0` with no traffic.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    /// Record a demand for `expert`. A hit refreshes recency; a miss loads the
    /// expert (unless capacity is zero), recycling the LRU victim if needed and
    /// reporting it so the caller can evict its bytes from the fast device.
    pub fn access(&mut self, expert: u32) -> CacheAccess {
        self.clock += 1;
        if let Some(last) = self.last_use.get_mut(&expert) {
            *last = self.clock;
            self.hits += 1;
            return CacheAccess::Hit;
        }

        self.misses += 1;
        if self.capacity == 0 {
            return CacheAccess::Miss {
                stored: false,
                evicted: None,
            };
        }

        let evicted = if self.len() >= self.capacity {
            let victim = self
                .last_use
                .iter()
                .min_by_key(|entry| *entry.1)
                .map(|(&id, _)| id);
            if let Some(id) = victim {
                self.last_use.remove(&id);
                self.evictions += 1;
            }
            victim
        } else {
            None
        };
        self.last_use.insert(expert, self.clock);
        CacheAccess::Miss {
            stored: true,
            evicted,
        }
    }

    /// Reserve a slot for a prefetched expert without counting a demand hit or
    /// miss. The expert becomes most-recently-used, so a subsequent real access
    /// is a hit. Returns the LRU victim if a full cache had to recycle a slot.
    pub fn prefetch_insert(&mut self, expert: u32) -> Option<u32> {
        if self.contains(expert) {
            self.clock += 1;
            self.last_use.insert(expert, self.clock);
            return None;
        }
        if self.capacity == 0 {
            return None;
        }
        self.clock += 1;
        let victim = if self.len() >= self.capacity {
            let victim = self
                .last_use
                .iter()
                .min_by_key(|entry| *entry.1)
                .map(|(&id, _)| id);
            if let Some(id) = victim {
                self.last_use.remove(&id);
                self.evictions += 1;
            }
            victim
        } else {
            None
        };
        self.last_use.insert(expert, self.clock);
        victim
    }

    /// Resident expert ids ordered from least- to most-recently used. Recency
    /// stamps come from a monotonic clock, so the order is fully deterministic.
    #[must_use]
    pub fn resident_experts(&self) -> Vec<u32> {
        let mut ids: Vec<(u32, u64)> = self
            .last_use
            .iter()
            .map(|(&id, &stamp)| (id, stamp))
            .collect();
        ids.sort_by_key(|&(_, stamp)| stamp);
        ids.into_iter().map(|(id, _)| id).collect()
    }

    /// The current least-recently-used expert, i.e. the next eviction victim.
    #[must_use]
    pub fn lru_expert(&self) -> Option<u32> {
        self.last_use
            .iter()
            .min_by_key(|entry| *entry.1)
            .map(|(&id, _)| id)
    }

    /// Drop all resident experts but keep the lifetime statistics.
    pub fn clear(&mut self) {
        self.last_use.clear();
    }
}

/// Ranked experts to upload before the layer that will use them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefetchPlan {
    pub experts: Vec<u32>,
}

impl PrefetchPlan {
    #[must_use]
    pub fn len(&self) -> usize {
        self.experts.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.experts.is_empty()
    }

    #[must_use]
    pub fn contains(&self, expert: u32) -> bool {
        self.experts.contains(&expert)
    }
}

/// Aggregate routing weights per expert and rank by total weight descending,
/// breaking ties by lower expert id. `ids` and `weights` are the flat
/// `[tokens, topk]` routing of a layer; the ranking is the online analogue of
/// the heatmap's hotness and serves as a cheap proxy for the next layer's
/// likely experts.
///
/// # Errors
///
/// Returns an error on a length mismatch or a non-finite routing weight.
pub fn aggregate_expert_scores(ids: &[u32], weights: &[f32]) -> Result<Vec<(u32, f32)>> {
    ensure!(
        ids.len() == weights.len(),
        "routing ids/weights length mismatch: {} vs {}",
        ids.len(),
        weights.len()
    );
    let mut scores: HashMap<u32, f32> = HashMap::new();
    for (&id, &weight) in ids.iter().zip(weights) {
        ensure!(
            weight.is_finite(),
            "non-finite routing weight for expert {id}"
        );
        *scores.entry(id).or_insert(0.0) += weight;
    }
    let mut ranked: Vec<(u32, f32)> = scores.into_iter().collect();
    ranked.sort_by(|&(a, sa), &(b, sb)| sb.total_cmp(&sa).then_with(|| a.cmp(&b)));
    Ok(ranked)
}

/// Top `max` expert ids by aggregated routing weight (see
/// [`aggregate_expert_scores`]).
///
/// # Errors
///
/// Propagates the validation errors of [`aggregate_expert_scores`].
pub fn prefetch_candidates(ids: &[u32], weights: &[f32], max: usize) -> Result<Vec<u32>> {
    let ranked = aggregate_expert_scores(ids, weights)?;
    Ok(ranked.into_iter().take(max).map(|(id, _)| id).collect())
}

/// Plan a prefetch for the next layer: rank the current layer's routed experts,
/// skip ones already resident, and take at most `max_new` within the cache's
/// free slots so prefetch never displaces a live expert. The caller turns the
/// plan into uploads via [`ExpertLruCache::prefetch_insert`].
///
/// # Errors
///
/// Propagates the validation errors of [`aggregate_expert_scores`].
pub fn plan_prefetch(
    cache: &ExpertLruCache,
    ids: &[u32],
    weights: &[f32],
    max_new: usize,
) -> Result<PrefetchPlan> {
    let ranked = aggregate_expert_scores(ids, weights)?;
    let limit = max_new.min(cache.free_slots());
    let experts = ranked
        .into_iter()
        .filter(|(id, _)| !cache.contains(*id))
        .take(limit)
        .map(|(id, _)| id)
        .collect();
    Ok(PrefetchPlan { experts })
}

/// Which dispatch path a step takes. Small-batch decode stays CPU-batched;
/// large-batch prefill uses the hot-resident path with selective offload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchMode {
    CpuBatched,
    HotResident,
}

/// Runtime policy for the LRU/prefetch path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeRuntimePolicy {
    pub prefetch_batch_threshold: usize,
}

impl MoeRuntimePolicy {
    #[must_use]
    pub const fn new(prefetch_batch_threshold: usize) -> Self {
        Self {
            prefetch_batch_threshold,
        }
    }

    /// Read `CRANE_MOE_PREFETCH_BATCH`, falling back to
    /// [`DEFAULT_PREFETCH_BATCH`].
    #[must_use]
    pub fn from_env() -> Self {
        Self::new(prefetch_batch_from_env().unwrap_or(DEFAULT_PREFETCH_BATCH))
    }

    /// Decode (few tokens) selects the CPU-batched path; prefill (batch at or
    /// above the threshold) selects hot-resident plus selective offload.
    #[must_use]
    pub fn mode_for_batch(&self, tokens: usize) -> DispatchMode {
        if tokens == 0 || tokens < self.prefetch_batch_threshold {
            DispatchMode::CpuBatched
        } else {
            DispatchMode::HotResident
        }
    }

    /// Whether prefetch should run for this batch size.
    #[must_use]
    pub fn prefetch_enabled(&self, tokens: usize) -> bool {
        self.mode_for_batch(tokens) == DispatchMode::HotResident
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_capacity_never_stores() {
        let mut cache = ExpertLruCache::new(0);
        assert_eq!(
            cache.access(1),
            CacheAccess::Miss {
                stored: false,
                evicted: None
            }
        );
        assert!(cache.is_empty());
        assert_eq!(cache.hit_rate(), 0.0);
        assert!(cache.prefetch_insert(1).is_none());
        assert!(cache.is_empty());
    }

    #[test]
    fn demand_access_counts_hits_and_misses() {
        let mut cache = ExpertLruCache::new(2);
        assert!(matches!(cache.access(1), CacheAccess::Miss { .. }));
        assert_eq!(cache.access(1), CacheAccess::Hit);
        assert!(matches!(cache.access(2), CacheAccess::Miss { .. }));
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 2);
        assert_eq!(cache.hit_rate(), 1.0 / 3.0);
    }

    #[test]
    fn lru_evicts_least_recently_used_victim() {
        let mut cache = ExpertLruCache::new(2);
        assert!(matches!(cache.access(1), CacheAccess::Miss { .. }));
        assert!(matches!(cache.access(2), CacheAccess::Miss { .. }));
        // Refresh 1 so 2 becomes the LRU victim.
        assert_eq!(cache.access(1), CacheAccess::Hit);
        assert_eq!(cache.lru_expert(), Some(2));
        assert_eq!(
            cache.access(3),
            CacheAccess::Miss {
                stored: true,
                evicted: Some(2)
            }
        );
        assert_eq!(cache.evictions(), 1);
        assert!(!cache.contains(2));
        assert!(cache.contains(1) && cache.contains(3));
    }

    #[test]
    fn byte_budget_derives_slot_count() {
        assert_eq!(ExpertLruCache::with_byte_budget(1024, 256).capacity(), 4);
        assert_eq!(ExpertLruCache::with_byte_budget(1000, 256).capacity(), 3);
        assert_eq!(ExpertLruCache::with_byte_budget(10, 0).capacity(), 0);
        assert_eq!(ExpertLruCache::with_byte_budget(5, 10).capacity(), 0);
    }

    #[test]
    fn resident_order_is_deterministic_lru_first() {
        let mut cache = ExpertLruCache::new(3);
        cache.access(7);
        cache.access(3);
        cache.access(9);
        cache.access(7);
        assert_eq!(cache.resident_experts(), vec![3, 9, 7]);
        assert_eq!(cache.lru_expert(), Some(3));
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.misses(), 3);
        assert_eq!(cache.hits(), 1);
    }

    #[test]
    fn prefetch_insert_does_not_count_demand_traffic() {
        let mut cache = ExpertLruCache::new(2);
        assert!(cache.prefetch_insert(4).is_none());
        assert!(cache.contains(4));
        assert_eq!(cache.hits(), 0);
        assert_eq!(cache.misses(), 0);
        assert_eq!(cache.access(4), CacheAccess::Hit);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.misses(), 0);
    }

    #[test]
    fn scores_aggregate_weights_with_stable_ties() {
        // Exact binary fractions keep the assertion free of FP drift.
        let ids = [5, 2, 5, 3, 2];
        let weights = [0.25, 0.5, 0.25, 0.75, 0.125];
        // 5 -> 0.5, 2 -> 0.625, 3 -> 0.75.
        let ranked = aggregate_expert_scores(&ids, &weights).unwrap();
        assert_eq!(ranked, vec![(3, 0.75), (2, 0.625), (5, 0.5)]);
        // Tie between 5 and 2 is broken by lower id once sums are equal.
        let ids = [5, 2];
        let weights = [0.5, 0.5];
        assert_eq!(
            aggregate_expert_scores(&ids, &weights).unwrap(),
            vec![(2, 0.5), (5, 0.5)]
        );
        assert_eq!(
            prefetch_candidates(&ids, &weights, 0).unwrap(),
            Vec::<u32>::new()
        );
    }

    #[test]
    fn scores_reject_bad_inputs() {
        assert!(aggregate_expert_scores(&[1, 2], &[0.5]).is_err());
        assert!(aggregate_expert_scores(&[1], &[f32::NAN]).is_err());
        assert!(aggregate_expert_scores(&[1], &[f32::INFINITY]).is_err());
        assert!(prefetch_candidates(&[1, 2], &[0.5], 1).is_err());
    }

    #[test]
    fn prefetch_plan_skips_resident_and_fills_free_slots_only() {
        let mut cache = ExpertLruCache::new(3);
        cache.access(9); // resident hot expert
        let ids = [9, 4, 4, 7, 2];
        let weights = [0.9, 0.4, 0.4, 0.3, 0.1];
        // Ranking: 9 (resident, skipped), 4, 7, 2. Two free slots -> [4, 7].
        let plan = plan_prefetch(&cache, &ids, &weights, 10).unwrap();
        assert_eq!(plan.experts, vec![4, 7]);
        assert_eq!(plan.len(), 2);
        assert!(!plan.contains(9));
        // Reserving both fills the cache without evicting the live expert.
        assert!(cache.prefetch_insert(4).is_none());
        assert!(cache.prefetch_insert(7).is_none());
        assert_eq!(cache.free_slots(), 0);
        assert_eq!(cache.evictions(), 0);
        assert_eq!(cache.access(4), CacheAccess::Hit);
    }

    #[test]
    fn dispatch_mode_splits_decode_and_prefill() {
        let policy = MoeRuntimePolicy::new(8);
        assert_eq!(policy.mode_for_batch(0), DispatchMode::CpuBatched);
        assert_eq!(policy.mode_for_batch(1), DispatchMode::CpuBatched);
        assert_eq!(policy.mode_for_batch(7), DispatchMode::CpuBatched);
        assert_eq!(policy.mode_for_batch(8), DispatchMode::HotResident);
        assert_eq!(policy.mode_for_batch(256), DispatchMode::HotResident);
        assert!(!policy.prefetch_enabled(1));
        assert!(policy.prefetch_enabled(64));
    }

    #[test]
    fn budget_parsers_are_pure() {
        assert_eq!(parse_budget(" 16 "), Some(16));
        assert_eq!(parse_budget("0"), Some(0));
        assert_eq!(parse_budget(""), None);
        assert_eq!(parse_budget("abc"), None);
        assert_eq!(parse_budget("-1"), None);
    }
}
