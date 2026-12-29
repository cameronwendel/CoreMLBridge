import Foundation

public struct StorageReclaimReport: Sendable {
    public let reclaimedBytes: Int64
    public let remainingBytes: Int64
    public let sufficient: Bool
    public let removed: [URL]
}

/// Operates only on direct children bearing an ownership marker; linked trees are never removed.
public enum ExperimentStorage {
    public static let marker = ".coremlbridge-experiment"
    public static func reclaim(root: URL, budgetBytes: Int64, requiredBytes: Int64, protected: Set<URL> = []) throws -> StorageReclaimReport {
        let fm = FileManager.default
        guard budgetBytes >= 0, requiredBytes >= 0 else { throw BridgeError("Storage limits must be nonnegative.") }
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        let resolvedRoot = root.standardizedFileURL.resolvingSymlinksInPath()
        let protectedPaths = protected.map { $0.standardizedFileURL.resolvingSymlinksInPath().path }
        let children = try fm.contentsOfDirectory(at: resolvedRoot, includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey, .contentModificationDateKey])
        var entries: [(url: URL, bytes: Int64, date: Date, eligible: Bool)] = []
        for item in children {
            let v = try item.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey, .contentModificationDateKey])
            guard v.isDirectory == true, v.isSymbolicLink != true else { continue }
            let marker = item.appendingPathComponent(Self.marker)
            let markerValues = try? marker.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard markerValues?.isRegularFile == true, markerValues?.isSymbolicLink != true else { continue }
            let path = item.resolvingSymlinksInPath().path
            let isProtected = protectedPaths.contains { $0 == path || $0.hasPrefix(path + "/") || path.hasPrefix($0 + "/") }
            var size: Int64 = 0
            if let e = fm.enumerator(at: item, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey]) {
                for case let file as URL in e {
                    let fv = try file.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey])
                    if fv.isSymbolicLink == true { e.skipDescendants(); continue }
                    if fv.isRegularFile == true { size += Int64(fv.fileSize ?? 0) }
                }
            }
            entries.append((item, size, v.contentModificationDate ?? .distantPast, !isProtected))
        }
        var remaining = entries.reduce(Int64(0)) { $0 + $1.bytes }
        var reclaimed: Int64 = 0
        var removed: [URL] = []
        guard let available = try resolvedRoot.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage else {
            throw BridgeError("Cannot determine available disk space; cleanup was not run.")
        }
        for entry in entries.filter(\.eligible).sorted(by: { $0.date < $1.date }) where requiredBytes <= budgetBytes {
            if remaining <= budgetBytes - min(requiredBytes, budgetBytes), requiredBytes <= budgetBytes, available + reclaimed >= requiredBytes { break }
            try fm.removeItem(at: entry.url)
            remaining -= entry.bytes; reclaimed += entry.bytes; removed.append(entry.url)
        }
        return StorageReclaimReport(reclaimedBytes: reclaimed, remainingBytes: remaining,
            sufficient: requiredBytes <= budgetBytes && remaining <= budgetBytes - min(requiredBytes, budgetBytes) && available + reclaimed >= requiredBytes, removed: removed)
    }
}
