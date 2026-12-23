// Runs Apple's built-in sound classifier (SNClassifierIdentifier.version1) over a file and prints
// music-related confidences per window, plus the wall time.
// Usage: swiftc -O -o apple_classify apple_classify.swift && ./apple_classify FILE.wav [windowSeconds] [overlap] [--labels]
import AVFoundation
import Foundation
import SoundAnalysis

let args = CommandLine.arguments
let url = URL(fileURLWithPath: args[1])
let window = args.count > 2 ? Double(args[2])! : 1.0
let overlap = args.count > 3 ? Double(args[3])! : 0.5

let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
let labels = request.knownClassifications
let interesting = labels.filter { label in
    ["music", "sing", "speech", "instrument", "guitar", "piano", "drum", "orchestra", "choir", "hum",
     "chant", "whistl", "beat", "synth", "violin", "bass", "rap", "percussion", "silence", "conversation"]
        .contains { label.lowercased().contains($0) }
}
if args.contains("--labels") {
    print("labels=\(labels.count)")
    print(interesting.sorted().joined(separator: ", "))
    switch request.windowDurationConstraint {
    case .enumeratedDurations(let values): print("window durations:", values.map { $0.seconds })
    case .durationRange(let range): print("window range:", range.start.seconds, "...", range.end.seconds)
    @unknown default: print("window constraint unknown")
    }
    exit(0)
}
request.windowDuration = CMTime(seconds: window, preferredTimescale: 48_000)
request.overlapFactor = overlap

final class Observer: NSObject, SNResultsObserving {
    var rows: [(Double, [String: Double])] = []
    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let result = result as? SNClassificationResult else { return }
        var values: [String: Double] = [:]
        for c in result.classifications { values[c.identifier] = c.confidence }
        rows.append((result.timeRange.start.seconds, values))
    }
    func request(_ request: SNRequest, didFailWithError error: Error) { print("failed: \(error)") }
}

let observer = Observer()
let analyzer = try SNAudioFileAnalyzer(url: url)
try analyzer.add(request, withObserver: observer)
let start = Date()
analyzer.analyze()
let elapsed = Date().timeIntervalSince(start)

let duration = try AVAudioFile(forReading: url).duration
print(String(format: "window=%.2fs overlap=%.2f windows=%d wall=%.3fs audio=%.1fs speed=%.0fx realtime",
             window, overlap, observer.rows.count, elapsed, duration, duration / elapsed))

let columns = ["music", "singing", "speech"]
print("t(s)   " + columns.map { $0.padding(toLength: 9, withPad: " ", startingAt: 0) }.joined(separator: " ")
      + "instrMax  top non-speech")
// One line per second: the max over windows that start in that second.
var bySecond: [Int: [String: Double]] = [:]
for (t, values) in observer.rows {
    let s = Int(t)
    var merged = bySecond[s] ?? [:]
    for (k, v) in values { merged[k] = max(merged[k] ?? 0, v) }
    bySecond[s] = merged
}
for s in bySecond.keys.sorted() {
    let v = bySecond[s]!
    let top = v.filter { !["speech", "music"].contains($0.key) }.max { $0.value < $1.value }
    let instruments = v.filter { k, _ in interesting.contains(k) && !["music", "singing", "speech", "silence", "humming", "whistling", "car_passing_by", "train_whistle", "thump_thud", "choir_singing", "rapping"].contains(k) }.values.max() ?? 0
    let cells = columns.map { String(format: "%-9.3f", v[$0] ?? 0) }.joined(separator: " ") + String(format: " %-9.3f", instruments)
    print(String(format: "%3d    ", s) + cells + " " + (top.map { String(format: "%@ %.2f", $0.key, $0.value) } ?? ""))
}

extension AVAudioFile {
    var duration: Double { Double(length) / fileFormat.sampleRate }
}
