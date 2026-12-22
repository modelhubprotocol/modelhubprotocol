// The helper's arguments: JSON values as the libraries' own types. Kept out
// of main.swift, whose globals the helper's tests do not see.

import CoreML
import Foundation

// ---- arguments ----

extension Dictionary where Key == String, Value == Any {
    func has(_ k: String) -> Bool { self[k] != nil && !(self[k] is NSNull) }

    func string(_ k: String) throws -> String {
        guard let v = self[k] as? String else { throw HelperError("\(k) is a string") }
        return v
    }
    func string(_ k: String, _ d: String) throws -> String { has(k) ? try string(k) : d }
    func optString(_ k: String) throws -> String? { has(k) ? try string(k) : nil }

    func number(_ k: String) throws -> NSNumber {
        guard let v = self[k] as? NSNumber, CFGetTypeID(v) != CFBooleanGetTypeID() else {
            throw HelperError("\(k) is a number")
        }
        return v
    }
    func float(_ k: String) throws -> Float { try number(k).floatValue }
    func float(_ k: String, _ d: Float) throws -> Float { has(k) ? try float(k) : d }
    func optFloat(_ k: String) throws -> Float? { has(k) ? try float(k) : nil }
    func double(_ k: String) throws -> Double { try number(k).doubleValue }
    func double(_ k: String, _ d: Double) throws -> Double { has(k) ? try double(k) : d }
    func optDouble(_ k: String) throws -> Double? { has(k) ? try double(k) : nil }
    func int(_ k: String) throws -> Int { try number(k).intValue }
    func int(_ k: String, _ d: Int) throws -> Int { has(k) ? try int(k) : d }
    func optInt(_ k: String) throws -> Int? { has(k) ? try int(k) : nil }
    func int32(_ k: String, _ d: Int32) throws -> Int32 { has(k) ? Int32(try int(k)) : d }
    func uint64(_ k: String) throws -> UInt64 { try number(k).uint64Value }
    func uint64(_ k: String, _ d: UInt64) throws -> UInt64 { has(k) ? try uint64(k) : d }
    func optUInt64(_ k: String) throws -> UInt64? { has(k) ? try uint64(k) : nil }

    func bool(_ k: String) throws -> Bool {
        guard let v = self[k] as? NSNumber, CFGetTypeID(v) == CFBooleanGetTypeID() else {
            throw HelperError("\(k) is true or false")
        }
        return v.boolValue
    }
    func bool(_ k: String, _ d: Bool) throws -> Bool { has(k) ? try bool(k) : d }
    func optBool(_ k: String) throws -> Bool? { has(k) ? try bool(k) : nil }

    func object(_ k: String) throws -> JSON {
        guard let v = self[k] as? JSON else { throw HelperError("\(k) is an object") }
        return v
    }
    func optObject(_ k: String) throws -> JSON? { has(k) ? try object(k) : nil }
    func objects(_ k: String) throws -> [JSON] {
        guard let v = self[k] as? [JSON] else { throw HelperError("\(k) is an array of objects") }
        return v
    }
    func strings(_ k: String) throws -> [String] {
        guard let v = self[k] as? [String] else { throw HelperError("\(k) is an array of strings") }
        return v
    }
    func optStrings(_ k: String) throws -> [String]? { has(k) ? try strings(k) : nil }
    func ints(_ k: String) throws -> [Int] {
        guard let v = self[k] as? [NSNumber] else { throw HelperError("\(k) is an array of integers") }
        return v.map(\.intValue)
    }
    func floats(_ k: String) throws -> [Float] {
        guard let v = self[k] as? [NSNumber] else { throw HelperError("\(k) is an array of numbers") }
        return v.map(\.floatValue)
    }

    /// Float samples: base64 float32 little-endian.
    func samples(_ k: String) throws -> [Float] {
        guard let s = self[k] as? String, let d = Data(base64Encoded: s), d.count % 4 == 0 else {
            throw HelperError("\(k) is base64 float32 little-endian samples")
        }
        return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    func optSamples(_ k: String) throws -> [Float]? { has(k) ? try samples(k) : nil }
    func data(_ k: String) throws -> Data {
        guard let s = self[k] as? String, let d = Data(base64Encoded: s) else { throw HelperError("\(k) is base64 data") }
        return d
    }

    /// A value named by its Swift case name, in snake case.
    func choice<T>(_ k: String, _ cases: [String: T]) throws -> T {
        guard let s = self[k] as? String, let v = cases[s] else {
            throw HelperError("\(k) is one of \(cases.keys.sorted().joined(separator: ", "))")
        }
        return v
    }
    func choice<T>(_ k: String, _ cases: [String: T], _ d: T) throws -> T { has(k) ? try choice(k, cases) : d }
    func optChoice<T>(_ k: String, _ cases: [String: T]) throws -> T? { has(k) ? try choice(k, cases) : nil }

    /// Refuses keys a function does not take, so a misspelt argument is not
    /// silently left at its default.
    func only(_ keys: String...) throws -> JSON {
        let extra = Set(self.keys).subtracting(keys)
        if !extra.isEmpty {
            throw HelperError("unknown argument \(extra.sorted().joined(separator: ", ")); this takes \(keys.joined(separator: ", "))")
        }
        return self
    }
}

// Setters: a field the JSON names replaces the value, which keeps the
// library's own default otherwise.
func set(_ j: JSON, _ k: String, _ v: inout Int) throws { if j.has(k) { v = try j.int(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Int?) throws { if j.has(k) { v = try j.int(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Float) throws { if j.has(k) { v = try j.float(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Float?) throws { if j.has(k) { v = try j.float(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Double) throws { if j.has(k) { v = try j.double(k) } }
func set(_ j: JSON, _ k: String, _ v: inout Bool) throws { if j.has(k) { v = try j.bool(k) } }
func set(_ j: JSON, _ k: String, _ v: inout String) throws { if j.has(k) { v = try j.string(k) } }

/// Cases of a String raw-value enum by raw value.
func rawCases<T: CaseIterable & RawRepresentable>(_ t: T.Type) -> [String: T] where T.RawValue == String {
    Dictionary(uniqueKeysWithValues: T.allCases.map { ($0.rawValue, $0) })
}

/// The case names of an enum, in snake case.
func namedCases<T: CaseIterable>(_ t: T.Type) -> [String: T] {
    Dictionary(uniqueKeysWithValues: T.allCases.map { (snake(String(describing: $0)), $0) })
}

let computeUnitsCases: [String: MLComputeUnits] = [
    "cpu_only": .cpuOnly, "cpu_and_gpu": .cpuAndGPU, "all": .all, "cpu_and_neural_engine": .cpuAndNeuralEngine,
]

func modelConfiguration(_ j: JSON?) throws -> MLModelConfiguration? {
    guard let j else { return nil }
    let c = MLModelConfiguration()
    _ = try j.only("compute_units", "allow_low_precision_accumulation_on_gpu")
    if j.has("compute_units") { c.computeUnits = try j.choice("compute_units", computeUnitsCases) }
    if let v = try j.optBool("allow_low_precision_accumulation_on_gpu") { c.allowLowPrecisionAccumulationOnGPU = v }
    return c
}
