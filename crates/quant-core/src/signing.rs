//! Offline pure-Rust Ed25519 manifest signing & verification (`SHA256SUMS` + `publisher.json`).

use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand_core::OsRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const PUBLISHER_SCHEMA_V1: &str = "anvil-quant-publisher/v1";
pub const SIGNATURE_SCHEMA_V1: &str = "anvil-quant-ed25519-sig/v1";

#[derive(Debug, Error)]
pub enum SigningError {
    #[error("io error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("json error at {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid hex/key bytes: {0}")]
    InvalidKey(String),
    #[error("signature verification FAILED: {0}")]
    VerificationFailed(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublisherProfile {
    pub schema: String,
    pub publisher: String,
    pub public_key_hex: String,
    pub key_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignatureEnvelope {
    pub schema: String,
    pub publisher: String,
    pub key_sha256: String,
    pub manifest_file: String,
    pub manifest_sha256: String,
    pub signature_hex: String,
}

pub fn generate_ed25519_keypair(
    publisher: &str,
    priv_out: &Path,
    pub_out: &Path,
) -> Result<PublisherProfile, SigningError> {
    let signing_key = SigningKey::generate(&mut OsRng);
    let verifying_key = signing_key.verifying_key();
    let pub_hex = hex::encode(verifying_key.to_bytes());
    let key_sha256 = hex::encode(Sha256::digest(verifying_key.to_bytes()));

    if let Some(p) = priv_out.parent() {
        fs::create_dir_all(p).map_err(|source| SigningError::Io {
            path: p.display().to_string(),
            source,
        })?;
    }
    fs::write(priv_out, format!("{}\n", hex::encode(signing_key.to_bytes()))).map_err(|source| {
        SigningError::Io {
            path: priv_out.display().to_string(),
            source,
        }
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(priv_out, fs::Permissions::from_mode(0o600)).map_err(|source| {
            SigningError::Io {
                path: priv_out.display().to_string(),
                source,
            }
        })?;
    }

    let profile = PublisherProfile {
        schema: PUBLISHER_SCHEMA_V1.to_string(),
        publisher: publisher.to_string(),
        public_key_hex: pub_hex,
        key_sha256,
    };
    if let Some(p) = pub_out.parent() {
        fs::create_dir_all(p).map_err(|source| SigningError::Io {
            path: p.display().to_string(),
            source,
        })?;
    }
    let json = serde_json::to_string_pretty(&profile).map_err(|source| SigningError::Json {
        path: pub_out.display().to_string(),
        source,
    })?;
    fs::write(pub_out, json).map_err(|source| SigningError::Io {
        path: pub_out.display().to_string(),
        source,
    })?;
    Ok(profile)
}

fn load_signing_key(priv_path: &Path) -> Result<SigningKey, SigningError> {
    let raw = fs::read_to_string(priv_path).map_err(|source| SigningError::Io {
        path: priv_path.display().to_string(),
        source,
    })?;
    let bytes = hex::decode(raw.trim()).map_err(|e| SigningError::InvalidKey(e.to_string()))?;
    let arr: [u8; 32] = bytes
        .try_into()
        .map_err(|_| SigningError::InvalidKey("private key must be 32 bytes".to_string()))?;
    Ok(SigningKey::from_bytes(&arr))
}

pub fn sign_directory_manifest(
    dir: &Path,
    publisher: &str,
    priv_key_path: &Path,
) -> Result<(PathBuf, SignatureEnvelope), SigningError> {
    let manifest_path = dir.join("SHA256SUMS");
    let manifest_bytes = fs::read(&manifest_path).map_err(|source| SigningError::Io {
        path: manifest_path.display().to_string(),
        source,
    })?;
    let sk = load_signing_key(priv_key_path)?;
    let vk = sk.verifying_key();
    let sig: Signature = sk.sign(&manifest_bytes);
    let env = SignatureEnvelope {
        schema: SIGNATURE_SCHEMA_V1.to_string(),
        publisher: publisher.to_string(),
        key_sha256: hex::encode(Sha256::digest(vk.to_bytes())),
        manifest_file: "SHA256SUMS".to_string(),
        manifest_sha256: hex::encode(Sha256::digest(&manifest_bytes)),
        signature_hex: hex::encode(sig.to_bytes()),
    };
    let out_path = dir.join("SIGNATURE.ed25519.json");
    let json = serde_json::to_string_pretty(&env).map_err(|source| SigningError::Json {
        path: out_path.display().to_string(),
        source,
    })?;
    fs::write(&out_path, json).map_err(|source| SigningError::Io {
        path: out_path.display().to_string(),
        source,
    })?;
    Ok((out_path, env))
}

pub fn verify_directory_signature(dir: &Path, pub_key_path: &Path) -> Result<SignatureEnvelope, SigningError> {
    let pub_raw = fs::read_to_string(pub_key_path).map_err(|source| SigningError::Io {
        path: pub_key_path.display().to_string(),
        source,
    })?;
    let profile: PublisherProfile = serde_json::from_str(&pub_raw).map_err(|source| SigningError::Json {
        path: pub_key_path.display().to_string(),
        source,
    })?;
    let pub_bytes = hex::decode(profile.public_key_hex.trim())
        .map_err(|e| SigningError::InvalidKey(e.to_string()))?;
    let pub_arr: [u8; 32] = pub_bytes
        .try_into()
        .map_err(|_| SigningError::InvalidKey("public key must be 32 bytes".to_string()))?;
    let vk = VerifyingKey::from_bytes(&pub_arr)
        .map_err(|e| SigningError::InvalidKey(e.to_string()))?;

    let sig_path = dir.join("SIGNATURE.ed25519.json");
    let sig_raw = fs::read_to_string(&sig_path).map_err(|source| SigningError::Io {
        path: sig_path.display().to_string(),
        source,
    })?;
    let env: SignatureEnvelope = serde_json::from_str(&sig_raw).map_err(|source| SigningError::Json {
        path: sig_path.display().to_string(),
        source,
    })?;
    if env.key_sha256 != profile.key_sha256 {
        return Err(SigningError::VerificationFailed(
            "signer key fingerprint does not match publisher.json".to_string(),
        ));
    }

    let manifest_path = dir.join(&env.manifest_file);
    let manifest_bytes = fs::read(&manifest_path).map_err(|source| SigningError::Io {
        path: manifest_path.display().to_string(),
        source,
    })?;
    let actual_hash = hex::encode(Sha256::digest(&manifest_bytes));
    if actual_hash != env.manifest_sha256 {
        return Err(SigningError::VerificationFailed(
            "SHA256SUMS digest changed after signing (tampered manifest)".to_string(),
        ));
    }
    let sig_bytes = hex::decode(env.signature_hex.trim())
        .map_err(|e| SigningError::VerificationFailed(e.to_string()))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| SigningError::VerificationFailed("signature must be 64 bytes".to_string()))?;
    let sig = Signature::from_bytes(&sig_arr);
    vk.verify(&manifest_bytes, &sig)
        .map_err(|e| SigningError::VerificationFailed(e.to_string()))?;
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn keygen_sign_verify_and_detect_1byte_tamper() {
        let tmp = TempDir::new().unwrap();
        let priv_k = tmp.path().join("ed25519.key");
        let pub_k = tmp.path().join("publisher.json");
        let pkg = tmp.path().join("pkg");
        fs::create_dir_all(&pkg).unwrap();
        fs::write(pkg.join("SHA256SUMS"), "0000  model.safetensors\n").unwrap();

        generate_ed25519_keypair("example-publisher", &priv_k, &pub_k).unwrap();
        sign_directory_manifest(&pkg, "example-publisher", &priv_k).unwrap();
        assert!(verify_directory_signature(&pkg, &pub_k).is_ok());

        // Flip 1 byte in SHA256SUMS -> must fail closed!
        fs::write(pkg.join("SHA256SUMS"), "0001  model.safetensors\n").unwrap();
        assert!(verify_directory_signature(&pkg, &pub_k).is_err());
    }
}
