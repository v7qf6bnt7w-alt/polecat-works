//! Zero-copy Python FFI bindings crate (upgraded to `pyo3` + `maturin` `cdylib` in Gate 4).

#[must_use]
pub const fn bindings_api_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
