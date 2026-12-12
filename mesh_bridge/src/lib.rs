//! Zero-copy mesh, boundary patch tagging, and solver coupling bridge (`mesh_bridge`).

/// Semantic surface/volume patch identifiers propagated across CAD, CFD, and FEA boundaries.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundaryPatchId {
    HotGasChamberWall = 1,
    AerospikePlugSurface = 2,
    CoolantChannelWetted = 3,
    InjectorFace = 4,
    StructuralMount = 5,
    OuterJacketAmbient = 6,
    NozzleLipBase = 7,
}

/// 64-byte cache-line-aligned Structure-of-Arrays buffer coupling thermal, fluid, and structural fields.
#[repr(C, align(64))]
#[derive(Clone, Debug, Default)]
pub struct FieldCouplingBuffer {
    pub x_m: Vec<f64>,
    pub y_m: Vec<f64>,
    pub z_m: Vec<f64>,
    pub wall_temp_k: Vec<f64>,
    pub heat_flux_w_m2: Vec<f64>,
    pub pressure_pa: Vec<f64>,
    pub von_mises_pa: Vec<f64>,
    pub patch_ids: Vec<u16>,
}

impl FieldCouplingBuffer {
    /// Allocate zero-initialized aligned SoA storage for `len` surface/cell stations.
    #[must_use]
    pub fn with_capacity(len: usize) -> Self {
        Self {
            x_m: Vec::with_capacity(len),
            y_m: Vec::with_capacity(len),
            z_m: Vec::with_capacity(len),
            wall_temp_k: Vec::with_capacity(len),
            heat_flux_w_m2: Vec::with_capacity(len),
            pressure_pa: Vec::with_capacity(len),
            von_mises_pa: Vec::with_capacity(len),
            patch_ids: Vec::with_capacity(len),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.x_m.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.x_m.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coupling_buffer_is_64_byte_aligned() {
        assert_eq!(align_of::<FieldCouplingBuffer>(), 64);
        let buf = FieldCouplingBuffer::with_capacity(16);
        assert!(buf.is_empty());
    }
}
