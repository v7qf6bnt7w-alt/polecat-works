using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using Leap71.AperiodicTiling;
using Leap71.LatticeLibrary;
using Leap71.ShapeKernel;
using PicoGK;
using PropulsionCEM.GkCore;

namespace PropulsionCEM.SkPropulsion;

public sealed record AerospikeSmokeArtifactResult(
    string VdbPath,
    float VolumeMm3,
    long VoxelMemoryBytes,
    int QuasiTileCount,
    JustificationLedger Ledger);

/// <summary>
/// Headless generative geometry smoke synthesizer proving live integration of
/// PicoGK (OpenVDB), ShapeKernel, LatticeLibrary, and QuasiCrystals.
/// </summary>
public static class AerospikeSmokeGenerator
{
    public static AerospikeSmokeArtifactResult GenerateSmokeArtifact(
        string vdbOutputPath,
        float voxelSizeMm = 0.6f,
        string? logPath = null)
    {
        string resolvedVdbPath = Path.GetFullPath(vdbOutputPath);
        string? outDir = Path.GetDirectoryName(resolvedVdbPath);
        if (!string.IsNullOrEmpty(outDir))
        {
            Directory.CreateDirectory(outDir);
        }

        string resolvedLogPath = logPath ?? Path.Combine(outDir ?? Path.GetTempPath(), "picogk_smoke.log");

        return NativeRuntimeBootstrap.RunHeadless(voxelSizeMm, resolvedLogPath, _ =>
        {
            var ledger = new JustificationLedger();

            // 1. ShapeKernel modulated cylindrical shroud segment (regenerative jacket proxy)
            var frame = new LocalFrame(new Vector3(0.0f, 0.0f, 0.0f));
            var shroud = new BasePipe(frame, fLength: 24.0f, fInnerRadius: 11.0f, fOuterRadius: 15.0f);
            shroud.SetPolarSteps(90);
            shroud.SetLengthSteps(24);
            shroud.SetRadialSteps(5);
            shroud.SetRadius(
                new SurfaceModulation((phi, zRatio) => 11.0f - 1.5f * MathF.Sin(zRatio * MathF.PI)),
                new SurfaceModulation(15.0f));
            Voxels voxShroud = shroud.voxConstruct();
            ledger.Record(new PhysicalJustificationTag(
                FeatureId: "regen_shroud_shell",
                Category: JustificationCategory.Structural,
                Rationale: "Hoop pressure containment wall shaped for convergent throat contraction",
                ConstraintMetric: "wall_thickness_min",
                TargetValue: 2.5,
                Units: "mm"));

            // 2. LatticeLibrary BCC structural stiffening core cell
            var cell = new CuboidCell(
                new Vector3(11.0f, -3.0f, 6.0f),
                new Vector3(15.5f, -3.0f, 6.0f),
                new Vector3(15.5f, 3.0f, 6.0f),
                new Vector3(11.0f, 3.0f, 6.0f),
                new Vector3(11.0f, -3.0f, 18.0f),
                new Vector3(15.5f, -3.0f, 18.0f),
                new Vector3(15.5f, 3.0f, 18.0f),
                new Vector3(11.0f, 3.0f, 18.0f));
            var bccLattice = new Lattice();
            new BodyCentreLattice().AddCell(
                ref bccLattice,
                cell,
                new ConstantBeamThickness(1.4f),
                nSubSamples: 2);
            Voxels voxLattice = new Voxels(bccLattice);
            voxShroud.BoolAdd(voxLattice);
            ledger.Record(new PhysicalJustificationTag(
                FeatureId: "axial_load_lattice_rib",
                Category: JustificationCategory.Structural,
                Rationale: "Body-centered strut reinforcement transferring thrust mount shear loads",
                ConstraintMetric: "strut_diameter",
                TargetValue: 1.4,
                Units: "mm"));

            // 3. QuasiCrystals aperiodic regenerative turbulence promoter seed
            var seedTile = new QuasiTile_04(new LocalFrame(new Vector3(0.0f, 0.0f, 12.0f)), 10.0f);
            var quasiCrystal = new QuasiCrystal(nGenerations: 1, aInitialTiles: new List<QuasiTile> { seedTile });
            int tileCount = quasiCrystal.aGetTileGeneration(0).Count;
            Voxels voxQuasi = quasiCrystal.voxGetWireframe(nGen: 0, fBeamR: 0.65f);
            voxShroud.BoolAdd(voxQuasi);
            ledger.Record(new PhysicalJustificationTag(
                FeatureId: "quasi_crystal_core",
                Category: JustificationCategory.Thermal,
                Rationale: "Aperiodic heat-exchanger ligament network promoting boundary-layer mixing",
                ConstraintMetric: "ligament_radius",
                TargetValue: 0.65,
                Units: "mm"));

            voxShroud.CalculateProperties(out float volumeMm3, out BBox3 _);
            long memBytes = voxShroud.nMemUsage();
            voxShroud.SaveToVdbFile(resolvedVdbPath);

            return new AerospikeSmokeArtifactResult(
                VdbPath: resolvedVdbPath,
                VolumeMm3: volumeMm3,
                VoxelMemoryBytes: memBytes,
                QuasiTileCount: tileCount,
                Ledger: ledger);
        });
    }
}
