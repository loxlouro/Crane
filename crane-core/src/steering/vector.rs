//! The [`SteeringVector`] data structure and its JSON persistence format.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::SteeringError;

/// Magic string stored in every saved vector file and validated on load.
pub const FORMAT_TAG: &str = "crane-steering-vector-v1";

/// Largest steering-vector file [`SteeringVector::load_json`] will read.
pub const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
/// Largest `hidden_size` accepted when parsing a vector file.
pub const MAX_HIDDEN_SIZE: usize = 65_536;
/// Largest number of layers accepted when parsing a vector file.
pub const MAX_LAYERS: usize = 4_096;

/// Per-layer activation-steering directions (UCVG control vector).
///
/// Maps a transformer layer index to a `hidden_size`-long `f32` direction.
/// Layers absent from the map are simply not steered.
///
/// # File format
///
/// Vectors persist as UTF-8 JSON (`.json` suffix suggested), one file per
/// trait. `hidden_size` guards against loading a vector extracted from a
/// different model, and `format` guards against future layout changes:
///
/// ```json
/// {
///   "format": "crane-steering-vector-v1",
///   "hidden_size": 4096,
///   "layers": { "12": [0.0, ...], "19": [0.0, ...] }
/// }
/// ```
///
/// JSON was chosen over a binary safetensors-style layout because steering
/// vectors are small (a few MB at most), human inspection and hand-editing
/// during calibration is genuinely useful, and `serde_json` is already a
/// workspace dependency — no new crates needed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SteeringVector {
    /// Hidden width every layer vector must have.
    pub hidden_size: usize,
    /// Layer index → direction vector (`hidden_size` elements).
    #[serde(with = "layer_map")]
    pub layers: BTreeMap<usize, Vec<f32>>,
}

/// Serde support: layer indices are `usize` at runtime but JSON object keys
/// are always strings, so `serde_json` would refuse to read back a map it
/// just wrote. This module stringifies keys on write and parses them on read.
mod layer_map {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<usize, Vec<f32>>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let as_strings: BTreeMap<String, &Vec<f32>> =
            map.iter().map(|(k, v)| (k.to_string(), v)).collect();
        as_strings.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<usize, Vec<f32>>, D::Error> {
        let as_strings: BTreeMap<String, Vec<f32>> = BTreeMap::deserialize(d)?;
        as_strings
            .into_iter()
            .map(|(k, v)| {
                k.parse::<usize>()
                    .map(|layer| (layer, v))
                    .map_err(serde::de::Error::custom)
            })
            .collect()
    }
}

impl SteeringVector {
    /// An empty vector for a model of the given hidden width.
    #[must_use]
    pub fn new(hidden_size: usize) -> Self {
        Self {
            hidden_size,
            layers: BTreeMap::new(),
        }
    }

    /// Insert (or replace) the direction for `layer`, validating its width.
    ///
    /// # Errors
    ///
    /// [`SteeringError::DimensionMismatch`] when `direction.len()` differs
    /// from [`SteeringVector::hidden_size`].
    pub fn insert_layer(
        &mut self,
        layer: usize,
        direction: Vec<f32>,
    ) -> Result<(), SteeringError> {
        if direction.len() != self.hidden_size {
            return Err(SteeringError::DimensionMismatch {
                expected: self.hidden_size,
                got: direction.len(),
                context: "insert_layer",
            });
        }
        self.layers.insert(layer, direction);
        Ok(())
    }

    /// The direction for `layer`, if present.
    #[must_use]
    pub fn get(&self, layer: usize) -> Option<&[f32]> {
        self.layers.get(&layer).map(Vec::as_slice)
    }

    /// Number of steered layers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Euclidean norm of `layer`'s direction.
    ///
    /// # Errors
    ///
    /// [`SteeringError::InvalidInput`] when the layer is absent.
    pub fn norm(&self, layer: usize) -> Result<f32, SteeringError> {
        let v = self
            .get(layer)
            .ok_or_else(|| SteeringError::InvalidInput(format!("no vector for layer {layer}")))?;
        Ok(v.iter().map(|x| x * x).sum::<f32>().sqrt())
    }

    /// Scale `layer`'s direction to unit length in place.
    ///
    /// # Errors
    ///
    /// The layer is absent, or its norm is zero (no direction to normalize).
    pub fn normalize_layer(&mut self, layer: usize) -> Result<(), SteeringError> {
        let n = self.norm(layer)?;
        if n <= f32::EPSILON {
            return Err(SteeringError::InvalidInput(format!(
                "layer {layer} has zero norm; cannot normalize"
            )));
        }
        let v = self
            .layers
            .get_mut(&layer)
            .expect("norm() proved the layer exists");
        for x in v.iter_mut() {
            *x /= n;
        }
        Ok(())
    }

    /// Serialize to the documented JSON format (pretty-printed).
    ///
    /// # Errors
    ///
    /// [`SteeringError::Format`] when serialization fails (dimensions too
    /// large for the JSON serializer — practically unreachable).
    pub fn to_json_string(&self) -> Result<String, SteeringError> {
        #[derive(Serialize)]
        struct File<'a> {
            format: &'static str,
            #[serde(flatten)]
            vector: &'a SteeringVector,
        }
        serde_json::to_string_pretty(&File {
            format: FORMAT_TAG,
            vector: self,
        })
        .map_err(|e| SteeringError::Format(e.to_string()))
    }

    /// Write the JSON representation to `path`.
    ///
    /// # Errors
    ///
    /// Serialization failure or an I/O error, wrapped as
    /// [`SteeringError::Format`].
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), SteeringError> {
        let json = self.to_json_string()?;
        std::fs::write(path, json).map_err(|e| SteeringError::Format(e.to_string()))
    }

    /// Parse a vector from JSON text, validating the format tag and that
    /// every layer vector matches `hidden_size`.
    ///
    /// # Errors
    ///
    /// [`SteeringError::Format`] on parse failure, missing/foreign format
    /// tag, or dimension mismatch inside any layer.
    pub fn from_json_str(json: &str) -> Result<Self, SteeringError> {
        #[derive(Deserialize)]
        struct File {
            format: String,
            #[serde(flatten)]
            vector: SteeringVector,
        }
        let file: File = serde_json::from_str(json)
            .map_err(|e| SteeringError::Format(format!("parse failed: {e}")))?;
        if file.format != FORMAT_TAG {
            return Err(SteeringError::Format(format!(
                "unsupported format {:?}; expected {FORMAT_TAG:?}",
                file.format
            )));
        }
        if file.vector.hidden_size > MAX_HIDDEN_SIZE {
            return Err(SteeringError::Format(format!(
                "hidden_size {} exceeds the maximum of {MAX_HIDDEN_SIZE}",
                file.vector.hidden_size
            )));
        }
        if file.vector.layers.len() > MAX_LAYERS {
            return Err(SteeringError::Format(format!(
                "{} layers exceed the maximum of {MAX_LAYERS}",
                file.vector.layers.len()
            )));
        }
        for (layer, v) in &file.vector.layers {
            if v.len() != file.vector.hidden_size {
                return Err(SteeringError::DimensionMismatch {
                    expected: file.vector.hidden_size,
                    got: v.len(),
                    context: "loaded file",
                });
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(SteeringError::Format(format!(
                    "layer {layer} contains a non-finite value"
                )));
            }
        }
        Ok(file.vector)
    }

    /// Load a vector saved with [`SteeringVector::save_json`], refusing
    /// files larger than [`MAX_FILE_BYTES`].
    ///
    /// # Errors
    ///
    /// I/O failure, oversized file, or validation failure, wrapped as
    /// [`SteeringError::Format`].
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, SteeringError> {
        let path = path.as_ref();
        let len = std::fs::metadata(path)
            .map_err(|e| SteeringError::Format(e.to_string()))?
            .len();
        if len > MAX_FILE_BYTES {
            return Err(SteeringError::Format(format!(
                "file is {len} bytes, over the {MAX_FILE_BYTES}-byte limit"
            )));
        }
        let json =
            std::fs::read_to_string(path).map_err(|e| SteeringError::Format(e.to_string()))?;
        Self::from_json_str(&json)
    }

    /// Confine a client-supplied relative path under `root`.
    ///
    /// Rejects absolute paths, empty paths, and any `..` component, then
    /// canonicalizes both sides and requires the joined path to stay inside
    /// the canonicalized root (this also resolves symlinks that would escape).
    ///
    /// # Errors
    ///
    /// [`SteeringError::Format`] when the path is empty, absolute, escapes
    /// `root`, or cannot be canonicalized (e.g. it does not exist).
    pub fn confine_path(root: &Path, relative: &str) -> Result<std::path::PathBuf, SteeringError> {
        let trimmed = relative.trim();
        if trimmed.is_empty() {
            return Err(SteeringError::Format("path is empty".into()));
        }
        let rel = Path::new(trimmed);
        if rel.is_absolute() {
            return Err(SteeringError::Format(
                "path must be relative to the server's steering directory".into(),
            ));
        }
        for comp in rel.components() {
            if matches!(comp, std::path::Component::ParentDir) {
                return Err(SteeringError::Format(
                    "path must not contain `..` components".into(),
                ));
            }
        }
        let canonical_root = root
            .canonicalize()
            .map_err(|e| SteeringError::Format(format!("steering dir unavailable: {e}")))?;
        let joined = root.join(rel);
        let canonical = joined
            .canonicalize()
            .map_err(|_| SteeringError::Format("control vector file not found".into()))?;
        if !canonical.starts_with(&canonical_root) {
            return Err(SteeringError::Format(
                "path escapes the server's steering directory".into(),
            ));
        }
        Ok(canonical)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(hidden: usize) -> SteeringVector {
        let mut v = SteeringVector::new(hidden);
        v.insert_layer(5, vec![1.0; hidden]).unwrap();
        v.insert_layer(11, vec![-0.5; hidden]).unwrap();
        v
    }

    #[test]
    fn insert_rejects_wrong_dimension() {
        let mut v = SteeringVector::new(8);
        let err = v.insert_layer(0, vec![0.0; 4]).unwrap_err();
        assert_eq!(
            err,
            SteeringError::DimensionMismatch {
                expected: 8,
                got: 4,
                context: "insert_layer",
            }
        );
    }

    #[test]
    fn json_round_trip_preserves_layers() {
        let original = sample(16);
        let json = original.to_json_string().unwrap();
        assert!(json.contains(FORMAT_TAG));
        let loaded = SteeringVector::from_json_str(&json).unwrap();
        assert_eq!(original, loaded);
        assert_eq!(loaded.layer_count(), 2);
        assert_eq!(loaded.get(5), Some(&[1.0_f32; 16][..]));
        assert_eq!(loaded.get(11), Some(&[-0.5_f32; 16][..]));
    }

    #[test]
    fn load_rejects_missing_format_tag() {
        let json = r#"{"hidden_size": 4, "layers": {}}"#;
        let err = SteeringVector::from_json_str(json).unwrap_err();
        assert!(matches!(err, SteeringError::Format(_)), "got {err}");
    }

    #[test]
    fn load_rejects_oversized_hidden_size() {
        let json = format!(
            r#"{{"format": "{FORMAT_TAG}", "hidden_size": {}, "layers": {{}}}}"#,
            MAX_HIDDEN_SIZE + 1
        );
        let err = SteeringVector::from_json_str(&json).unwrap_err();
        assert!(matches!(err, SteeringError::Format(_)), "got {err}");
    }

    #[test]
    fn load_rejects_oversized_file() {
        let dir = std::env::temp_dir().join("crane-steering-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("oversized.json");
        std::fs::write(&path, "x".repeat(MAX_FILE_BYTES as usize + 1)).unwrap();
        let err = SteeringVector::load_json(&path).unwrap_err();
        assert!(matches!(err, SteeringError::Format(_)), "got {err}");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn confine_accepts_relative_under_root() {
        let root = std::env::temp_dir().join("crane-steering-confine");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("vec.json"), "x").unwrap();
        let p = SteeringVector::confine_path(&root, "vec.json").unwrap();
        assert!(p.starts_with(root.canonicalize().unwrap()));
        // A nested path that does not exist is rejected as "not found", not
        // as an escape, and a nested path that exists is accepted.
        assert!(SteeringVector::confine_path(&root, "missing/vec.json").is_err());
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub/vec.json"), "x").unwrap();
        let p = SteeringVector::confine_path(&root, "sub/vec.json").unwrap();
        assert!(p.starts_with(root.canonicalize().unwrap()));
    }

    #[test]
    fn confine_rejects_escape_attempts() {
        let root = std::env::temp_dir().join("crane-steering-confine");
        std::fs::create_dir_all(&root).unwrap();
        for bad in ["", "../outside.json", "/etc/passwd", "sub/../../outside.json"] {
            let err = SteeringVector::confine_path(&root, bad).unwrap_err();
            assert!(matches!(err, SteeringError::Format(_)), "path {bad:?}: got {err}");
        }
    }

    #[test]
    fn load_rejects_dimension_mismatch() {
        let json = r#"
            {"format": "crane-steering-vector-v1",
             "hidden_size": 8,
             "layers": {"3": [1.0, 2.0, 3.0]}}"#;
        let err = SteeringVector::from_json_str(json).unwrap_err();
        assert_eq!(
            err,
            SteeringError::DimensionMismatch {
                expected: 8,
                got: 3,
                context: "loaded file",
            }
        );
    }

    #[test]
    fn save_and_load_round_trip_on_disk() {
        let dir = std::env::temp_dir().join("crane-steering-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("roundtrip.json");
        let original = sample(4);
        original.save_json(&path).unwrap();
        let loaded = SteeringVector::load_json(&path).unwrap();
        assert_eq!(original, loaded);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn normalize_layer_scales_to_unit_norm() {
        let mut v = SteeringVector::new(3);
        v.insert_layer(2, vec![3.0, 0.0, 4.0]).unwrap();
        v.normalize_layer(2).unwrap();
        assert!((v.norm(2).unwrap() - 1.0).abs() < 1e-6);
    }
}
