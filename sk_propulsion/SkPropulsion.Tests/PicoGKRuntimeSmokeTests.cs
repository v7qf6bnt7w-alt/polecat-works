using System;
using System.IO;
using PropulsionCEM.SkPropulsion;
using Xunit;

namespace PropulsionCEM.SkPropulsion.Tests;

public class PicoGKRuntimeSmokeTests
{
    [Fact]
    public void ShapeKernelLatticeAndQuasiCrystalSynthesizeValidOpenVdbArtifact()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "propulsion_cem_gate1_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        string vdbPath = Path.Combine(tempDir, "smoke_aerospike.vdb");
        string logPath = Path.Combine(tempDir, "picogk_smoke.log");

        try
        {
            AerospikeSmokeArtifactResult result = AerospikeSmokeGenerator.GenerateSmokeArtifact(
                vdbOutputPath: vdbPath,
                voxelSizeMm: 0.6f,
                logPath: logPath);

            Assert.True(File.Exists(result.VdbPath), $"Expected OpenVDB output at {result.VdbPath}");
            Assert.True(result.VolumeMm3 > 100.0f, $"Expected positive voxel volume, got {result.VolumeMm3} mm^3");
            Assert.True(result.VoxelMemoryBytes > 0);
            Assert.True(result.QuasiTileCount >= 1);
            Assert.Equal(3, result.Ledger.Entries.Count);

            byte[] header = new byte[4];
            using (FileStream fs = File.OpenRead(result.VdbPath))
            {
                int bytesRead = fs.Read(header, 0, header.Length);
                Assert.Equal(4, bytesRead);
            }

            // OpenVDB magic bytes little-endian: " BDV" (0x20, 0x42, 0x44, 0x56)
            Assert.Equal(0x20, header[0]);
            Assert.Equal(0x42, header[1]);
            Assert.Equal(0x44, header[2]);
            Assert.Equal(0x56, header[3]);
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }
}
