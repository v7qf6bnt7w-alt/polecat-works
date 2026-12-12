# Explicit OpenVDB 13 source manifest for PicoVDB.
set(PICOVDB_SOURCES
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/Grid.cc

    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/io/Archive.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/io/Compression.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/io/DelayedLoadMetadata.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/io/File.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/io/GridDescriptor.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/io/Queue.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/io/Stream.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/io/TempFile.cc

    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/math/Half.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/math/Maps.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/math/Proximity.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/math/QuantizedUnitVec.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/math/Transform.cc

    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/Metadata.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/MetaMap.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/openvdb.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/Platform.cc

    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/points/AttributeArray.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/points/AttributeArrayString.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/points/AttributeGroup.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/points/AttributeSet.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/points/StreamCompression.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/points/points.cc

    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/util/Assert.cc
    ${PICOVDB_OPENVDB_LIBRARY_ROOT}/util/Formats.cc
)
