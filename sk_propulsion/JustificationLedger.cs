using System;
using System.Collections.Generic;

namespace PropulsionCEM.SkPropulsion;

public enum JustificationCategory
{
    Thermal,
    Hydraulic,
    Structural,
    Aerodynamic,
    Manufacturing,
}

public sealed record PhysicalJustificationTag(
    string FeatureId,
    JustificationCategory Category,
    string Rationale,
    string ConstraintMetric,
    double TargetValue,
    string Units);

public sealed class JustificationLedger
{
    private readonly List<PhysicalJustificationTag> _entries = new();

    public IReadOnlyList<PhysicalJustificationTag> Entries => _entries;

    public void Record(PhysicalJustificationTag tag)
    {
        ArgumentNullException.ThrowIfNull(tag);
        _entries.Add(tag);
    }
}
