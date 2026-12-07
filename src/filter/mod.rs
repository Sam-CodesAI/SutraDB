use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};
use regex::{Regex, RegexBuilder};
use serde_json::Value;
use crate::error::SutraError;

pub const MAX_FILTER_DEPTH: usize = 32;

static REGEX_CACHE: OnceLock<RwLock<HashMap<String, Option<Regex>>>> = OnceLock::new();

fn get_cached_regex(pattern: &str) -> Option<Regex> {
    let lock = REGEX_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(cache) = lock.read() {
        if let Some(entry) = cache.get(pattern) {
            return entry.clone();
        }
    }
    let compiled = RegexBuilder::new(pattern)
        .size_limit(1 << 20)
        .dfa_size_limit(1 << 20)
        .build()
        .ok();
    if let Ok(mut cache) = lock.write() {
        if cache.len() >= 1024 {
            cache.clear();
        }
        cache.insert(pattern.to_string(), compiled.clone());
    }
    compiled
}

pub mod index;
pub use index::SecondaryMetadataIndex;

/// Converts a civil date (year, month 1..=12, day 1..=31) to days since 1970-01-01 (Howard Hinnant algorithm).
#[inline]
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m_adj = if m > 2 { m - 3 } else { m + 9 } as u64;
    let doy = (153 * m_adj + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[inline]
fn parse_ascii_digits(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut acc = 0u32;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(acc)
}

#[inline]
fn max_day_in_month(year: i64, month: u32) -> Option<u32> {
    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    Some(match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap { 29 } else { 28 },
        _ => return None,
    })
}

/// Zero-dependency ISO-8601 / RFC 3339 parser supporting `YYYY-MM-DD`, `YYYY-MM-DDTHH:MM[:SS[.fff]]`,
/// and optional `Z` or `±HH:MM` / `±HHMM` timezone offsets, returning UTC Unix epoch milliseconds.
pub fn parse_iso8601_epoch_ms(raw: &str) -> Option<i64> {
    if !raw.is_ascii() {
        return None;
    }
    let b = raw.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let year = parse_ascii_digits(&b[0..4])? as i64;
    let month = parse_ascii_digits(&b[5..7])?;
    let day = parse_ascii_digits(&b[8..10])?;
    let max_day = max_day_in_month(year, month)?;
    if day == 0 || day > max_day {
        return None;
    }

    let days = days_from_civil(year, month, day);
    if b.len() == 10 {
        return days.checked_mul(86_400_000);
    }

    if !matches!(b[10], b'T' | b't' | b' ') {
        return None;
    }
    // Minimum after separator: HH:MM (5 bytes)
    let mut pos = 11;
    if pos + 5 > b.len() || b[pos + 2] != b':' {
        return None;
    }
    let hour = parse_ascii_digits(&b[pos..pos + 2])?;
    let minute = parse_ascii_digits(&b[pos + 3..pos + 5])?;
    if hour > 23 || minute > 59 {
        return None;
    }
    pos += 5;

    let mut second = 0u32;
    let mut millis = 0i64;
    if pos < b.len() && b[pos] == b':' {
        pos += 1;
        if pos + 2 > b.len() {
            return None;
        }
        second = parse_ascii_digits(&b[pos..pos + 2])?;
        if second > 59 {
            return None;
        }
        pos += 2;

        if pos < b.len() && b[pos] == b'.' {
            pos += 1;
            let frac_start = pos;
            while pos < b.len() && b[pos].is_ascii_digit() {
                pos += 1;
            }
            let frac_len = pos - frac_start;
            if frac_len == 0 || frac_len > 9 {
                return None;
            }
            let mut mult = 100i64;
            for &d in &b[frac_start..frac_start + frac_len.min(3)] {
                millis += ((d - b'0') as i64) * mult;
                mult /= 10;
            }
        }
    }

    let tz_offset_secs: i64 = if pos == b.len() {
        0
    } else {
        let tz = &b[pos..];
        if tz == b"Z" || tz == b"z" {
            0
        } else if tz.len() == 6 && matches!(tz[0], b'+' | b'-') && tz[3] == b':' {
            let sign = if tz[0] == b'-' { -1i64 } else { 1i64 };
            let tzh = parse_ascii_digits(&tz[1..3])? as i64;
            let tzm = parse_ascii_digits(&tz[4..6])? as i64;
            if tzh > 23 || tzm > 59 {
                return None;
            }
            sign * (tzh * 3600 + tzm * 60)
        } else if tz.len() == 5 && matches!(tz[0], b'+' | b'-') {
            let sign = if tz[0] == b'-' { -1i64 } else { 1i64 };
            let tzh = parse_ascii_digits(&tz[1..3])? as i64;
            let tzm = parse_ascii_digits(&tz[3..5])? as i64;
            if tzh > 23 || tzm > 59 {
                return None;
            }
            sign * (tzh * 3600 + tzm * 60)
        } else {
            return None;
        }
    };

    let secs = days
        .checked_mul(86_400)?
        .checked_add((hour as i64) * 3600 + (minute as i64) * 60 + (second as i64))?
        .checked_sub(tz_offset_secs)?;
    secs.checked_mul(1000)?.checked_add(millis)
}

/// Exact comparison between signed 64-bit integer `i` and `f64` without 53-bit significand loss.
#[inline]
pub fn cmp_i64_f64(i: i64, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0; // exact in IEEE-754 f64 (2^63)
    if f < -TWO_POW_63 {
        return Some(Ordering::Greater);
    }
    if f == -TWO_POW_63 {
        return Some(i.cmp(&i64::MIN));
    }
    if f >= TWO_POW_63 {
        return Some(Ordering::Less);
    }
    let f_trunc = f.trunc();
    let t = f_trunc as i64;
    let frac = f - f_trunc;
    Some(match i.cmp(&t) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            if frac > 0.0 {
                Ordering::Less
            } else if frac < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
    })
}

/// Exact comparison between unsigned 64-bit integer `u` and `f64`.
#[inline]
pub fn cmp_u64_f64(u: u64, f: f64) -> Option<Ordering> {
    if f.is_nan() {
        return None;
    }
    if f < 0.0 {
        return Some(Ordering::Greater);
    }
    const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0; // exact in IEEE-754 f64 (2^64)
    if f >= TWO_POW_64 {
        return Some(Ordering::Less);
    }
    let f_trunc = f.trunc();
    let t = f_trunc as u64;
    let frac = f - f_trunc;
    Some(match u.cmp(&t) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            if frac > 0.0 {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        }
    })
}

/// Exact mathematical ordering between two JSON numbers, preserving full 64-bit integer precision.
pub fn cmp_json_numbers(na: &serde_json::Number, nb: &serde_json::Number) -> Option<Ordering> {
    if let (Some(ia), Some(ib)) = (na.as_i64(), nb.as_i64()) {
        return Some(ia.cmp(&ib));
    }
    if let (Some(ua), Some(ub)) = (na.as_u64(), nb.as_u64()) {
        return Some(ua.cmp(&ub));
    }
    if let (Some(_), Some(_)) = (na.as_i64(), nb.as_u64()) {
        return Some(Ordering::Less);
    }
    if let (Some(_), Some(_)) = (na.as_u64(), nb.as_i64()) {
        return Some(Ordering::Greater);
    }
    if let (Some(ia), Some(fb)) = (na.as_i64(), nb.as_f64()) {
        return cmp_i64_f64(ia, fb);
    }
    if let (Some(fa), Some(ib)) = (na.as_f64(), nb.as_i64()) {
        return cmp_i64_f64(ib, fa).map(Ordering::reverse);
    }
    if let (Some(ua), Some(fb)) = (na.as_u64(), nb.as_f64()) {
        return cmp_u64_f64(ua, fb);
    }
    if let (Some(fa), Some(ub)) = (na.as_f64(), nb.as_u64()) {
        return cmp_u64_f64(ub, fa).map(Ordering::reverse);
    }
    if let (Some(fa), Some(fb)) = (na.as_f64(), nb.as_f64()) {
        return fa.partial_cmp(&fb);
    }
    None
}

fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(ba), Value::Bool(bb)) => ba == bb,
        (Value::String(sa), Value::String(sb)) => sa == sb,
        (Value::Number(na), Value::Number(nb)) => {
            if na == nb {
                return true;
            }
            cmp_json_numbers(na, nb) == Some(Ordering::Equal)
        }
        (Value::Array(aa), Value::Array(ab)) => {
            aa.len() == ab.len() && aa.iter().zip(ab.iter()).all(|(x, y)| values_equal(x, y))
        }
        (Value::Object(oa), Value::Object(ob)) => {
            oa.len() == ob.len()
                && oa
                    .iter()
                    .all(|(k, va)| ob.get(k).is_some_and(|vb| values_equal(va, vb)))
        }
        _ => false,
    }
}

/// Evaluates JSON condition AST against metadata values.
pub struct FilterEngine;

impl FilterEngine {
    /// Validates a metadata filter AST upfront for unknown `$`-prefixed operators
    /// and excessive recursion depth (`> MAX_FILTER_DEPTH`).
    pub fn validate(filter: Option<&Value>) -> Result<(), SutraError> {
        Self::validate_with_depth(filter, 0)
    }

    fn validate_with_depth(filter: Option<&Value>, depth: usize) -> Result<(), SutraError> {
        if depth > MAX_FILTER_DEPTH {
            return Err(SutraError::InvalidQuery(format!(
                "Filter nesting depth exceeds maximum allowed depth of {}",
                MAX_FILTER_DEPTH
            )));
        }
        let filter = match filter {
            Some(f) if !f.is_null() => f,
            _ => return Ok(()),
        };
        let filter_obj = match filter.as_object() {
            Some(obj) if !obj.is_empty() => obj,
            _ => return Ok(()),
        };
        for (key, val) in filter_obj {
            match key.as_str() {
                "$and" | "$or" => {
                    if let Some(arr) = val.as_array() {
                        for sub in arr {
                            Self::validate_with_depth(Some(sub), depth + 1)?;
                        }
                    }
                }
                "$not" => {
                    Self::validate_with_depth(Some(val), depth + 1)?;
                }
                k if k.starts_with('$') => {
                    return Err(SutraError::InvalidQuery(format!(
                        "Unknown filter operator '{}'",
                        k
                    )));
                }
                _ => {
                    Self::validate_condition_operators(val)?;
                }
            }
        }
        Ok(())
    }

    fn validate_condition_operators(condition: &Value) -> Result<(), SutraError> {
        if let Value::Object(map) = condition {
            let has_op = map.keys().any(|k| k.starts_with('$'));
            if has_op {
                for op in map.keys() {
                    if !matches!(
                        op.as_str(),
                        "$eq"
                            | "$ne"
                            | "$gt"
                            | "$gte"
                            | "$lt"
                            | "$lte"
                            | "$in"
                            | "$nin"
                            | "$contains"
                            | "$all"
                            | "$size"
                            | "$exists"
                            | "$regex"
                            | "$geo_within"
                            | "$geo_box"
                    ) {
                        return Err(SutraError::InvalidQuery(format!(
                            "Unknown filter operator '{}'",
                            op
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn match_value(field_value: Option<&Value>, condition: &Value) -> bool {
        Self::match_value_checked(field_value, condition).unwrap_or(false)
    }

    pub fn match_value_checked(
        field_value: Option<&Value>,
        condition: &Value,
    ) -> Result<bool, SutraError> {
        Ok(match condition {
            Value::Object(map) => {
                // If map has no $-prefixed operator keys, treat as direct literal object comparison
                let has_op = map.keys().any(|k| k.starts_with('$'));
                if !has_op {
                    return Ok(field_value.is_some_and(|v| values_equal(v, condition)));
                }

                for (op, target) in map {
                    match op.as_str() {
                        "$eq" => {
                            if target.is_null() {
                                if let Some(v) = field_value {
                                    if !v.is_null() {
                                        return Ok(false);
                                    }
                                }
                            } else if let Some(v @ Value::Array(arr)) = field_value {
                                if target.is_array() {
                                    if !values_equal(v, target) {
                                        return Ok(false);
                                    }
                                } else if !arr.iter().any(|item| values_equal(item, target)) {
                                    return Ok(false);
                                }
                            } else if !field_value.is_some_and(|v| values_equal(v, target)) {
                                return Ok(false);
                            }
                        }
                        "$ne" => {
                            if target.is_null() {
                                match field_value {
                                    None => return Ok(false),
                                    Some(v) if v.is_null() => return Ok(false),
                                    _ => {}
                                }
                            } else if let Some(v @ Value::Array(arr)) = field_value {
                                if target.is_array() {
                                    if values_equal(v, target) {
                                        return Ok(false);
                                    }
                                } else if arr.iter().any(|item| values_equal(item, target)) {
                                    return Ok(false);
                                }
                            } else if field_value.is_some_and(|v| values_equal(v, target)) {
                                return Ok(false);
                            }
                        }
                        "$gt" => {
                            if !compare_values(field_value, target, &|o| o == Ordering::Greater) {
                                return Ok(false);
                            }
                        }
                        "$gte" => {
                            if !compare_values(field_value, target, &|o| {
                                matches!(o, Ordering::Greater | Ordering::Equal)
                            }) {
                                return Ok(false);
                            }
                        }
                        "$lt" => {
                            if !compare_values(field_value, target, &|o| o == Ordering::Less) {
                                return Ok(false);
                            }
                        }
                        "$lte" => {
                            if !compare_values(field_value, target, &|o| {
                                matches!(o, Ordering::Less | Ordering::Equal)
                            }) {
                                return Ok(false);
                            }
                        }
                        "$in" => {
                            if let Value::Array(arr) = target {
                                if let Some(val) = field_value {
                                    let matched = match val {
                                        Value::Array(field_arr) => {
                                            arr.iter().any(|t| values_equal(val, t))
                                                || field_arr
                                                    .iter()
                                                    .any(|item| arr.iter().any(|t| values_equal(item, t)))
                                        }
                                        _ => arr.iter().any(|t| values_equal(val, t)),
                                    };
                                    if !matched {
                                        return Ok(false);
                                    }
                                } else {
                                    return Ok(false);
                                }
                            } else {
                                return Ok(false);
                            }
                        }
                        "$nin" => {
                            if let Value::Array(arr) = target {
                                if let Some(val) = field_value {
                                    let matched = match val {
                                        Value::Array(field_arr) => {
                                            arr.iter().any(|t| values_equal(val, t))
                                                || field_arr
                                                    .iter()
                                                    .any(|item| arr.iter().any(|t| values_equal(item, t)))
                                        }
                                        _ => arr.iter().any(|t| values_equal(val, t)),
                                    };
                                    if matched {
                                        return Ok(false);
                                    }
                                }
                            }
                        }
                        "$contains" => match field_value {
                            Some(Value::Array(arr)) => {
                                if !arr.iter().any(|item| values_equal(item, target)) {
                                    return Ok(false);
                                }
                            }
                            Some(Value::String(s)) => {
                                let target_str = match target {
                                    Value::String(ts) => ts.as_str(),
                                    _ => return Ok(false),
                                };
                                if !s.contains(target_str) {
                                    return Ok(false);
                                }
                            }
                            _ => return Ok(false),
                        },
                        "$all" => match (field_value, target) {
                            (Some(Value::Array(field_arr)), Value::Array(target_arr)) => {
                                if !target_arr
                                    .iter()
                                    .all(|t| field_arr.iter().any(|f| values_equal(f, t)))
                                {
                                    return Ok(false);
                                }
                            }
                            _ => return Ok(false),
                        },
                        "$size" => match (field_value, target) {
                            (Some(Value::Array(field_arr)), Value::Number(num)) => {
                                if let Some(expected_len) = num.as_u64() {
                                    if field_arr.len() != expected_len as usize {
                                        return Ok(false);
                                    }
                                } else {
                                    return Ok(false);
                                }
                            }
                            (Some(Value::String(s)), Value::Number(num)) => {
                                if let Some(expected_len) = num.as_u64() {
                                    if s.len() != expected_len as usize {
                                        return Ok(false);
                                    }
                                } else {
                                    return Ok(false);
                                }
                            }
                            _ => return Ok(false),
                        },
                        "$exists" => {
                            let exists = field_value.is_some_and(|v| !v.is_null());
                            let expected = target.as_bool().unwrap_or(false);
                            if exists != expected {
                                return Ok(false);
                            }
                        }
                        "$regex" => {
                            let pattern = match target.as_str() {
                                Some(p) => p,
                                None => return Ok(false),
                            };
                            let re = match get_cached_regex(pattern) {
                                Some(r) => r,
                                None => return Ok(false),
                            };
                            let matched = match field_value {
                                Some(Value::String(s)) => re.is_match(s),
                                Some(Value::Array(arr)) => arr
                                    .iter()
                                    .any(|item| matches!(item, Value::String(s) if re.is_match(s))),
                                _ => false,
                            };
                            if !matched {
                                return Ok(false);
                            }
                        }
                        "$geo_within" => {
                            let point = match field_value.and_then(extract_lat_lon) {
                                Some(p) => p,
                                None => return Ok(false),
                            };

                            let (center, radius_meters) = match target {
                                Value::Object(map) => {
                                    let center = map.get("center").and_then(extract_lat_lon);
                                    let radius = map
                                        .get("radius_meters")
                                        .and_then(|v| v.as_f64())
                                        .or_else(|| {
                                            map.get("radius_km").and_then(|v| v.as_f64().map(|km| km * 1000.0))
                                        });
                                    match (center, radius) {
                                        (Some(c), Some(r)) => (c, r),
                                        _ => return Ok(false),
                                    }
                                }
                                _ => return Ok(false),
                            };

                            let dist = haversine_distance(point.0, point.1, center.0, center.1);
                            if !radius_meters.is_finite() || radius_meters < 0.0 || !dist.is_finite() || dist > radius_meters {
                                return Ok(false);
                            }
                        }
                        "$geo_box" => {
                            let point = match field_value.and_then(extract_lat_lon) {
                                Some(p) => p,
                                None => return Ok(false),
                            };

                            let bounds = match target {
                                Value::Array(arr) if arr.len() >= 4 => {
                                    match (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64(), arr[3].as_f64()) {
                                        (Some(min_lat), Some(min_lon), Some(max_lat), Some(max_lon)) => {
                                            Some((min_lat, min_lon, max_lat, max_lon))
                                        }
                                        _ => None,
                                    }
                                }
                                Value::Object(map) => {
                                    if let (Some(bl), Some(tr)) = (
                                        map.get("bottom_left").and_then(extract_lat_lon),
                                        map.get("top_right").and_then(extract_lat_lon),
                                    ) {
                                        let min_lat = bl.0.min(tr.0);
                                        let max_lat = bl.0.max(tr.0);
                                        let min_lon = bl.1.min(tr.1);
                                        let max_lon = bl.1.max(tr.1);
                                        Some((min_lat, min_lon, max_lat, max_lon))
                                    } else if let (Some(min_lat), Some(min_lon), Some(max_lat), Some(max_lon)) = (
                                        map.get("min_lat").and_then(|v| v.as_f64()),
                                        map.get("min_lon").and_then(|v| v.as_f64()),
                                        map.get("max_lat").and_then(|v| v.as_f64()),
                                        map.get("max_lon").and_then(|v| v.as_f64()),
                                    ) {
                                        Some((min_lat, min_lon, max_lat, max_lon))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };

                            match bounds {
                                Some((min_lat, min_lon, max_lat, max_lon)) => {
                                    let (lat, lon) = point;
                                    if lat < min_lat || lat > max_lat || lon < min_lon || lon > max_lon {
                                        return Ok(false);
                                    }
                                }
                                None => return Ok(false),
                            }
                        }
                        unknown_op => {
                            return Err(SutraError::InvalidQuery(format!(
                                "Unknown filter operator '{}'",
                                unknown_op
                            )));
                        }
                    }
                }
                true
            }
            Value::Null => match field_value {
                None => true,
                Some(v) => v.is_null(),
            },
            Value::Array(_) => field_value.is_some_and(|v| values_equal(v, condition)),
            _ => match field_value {
                Some(Value::Array(arr)) => arr.iter().any(|item| values_equal(item, condition)),
                Some(v) => values_equal(v, condition),
                None => false,
            },
        })
    }

    pub fn resolve_path<'a>(val: Option<&'a Value>, path: &str) -> Option<&'a Value> {
        let mut curr = val?;
        if let Value::Object(map) = curr {
            if let Some(v) = map.get(path) {
                return Some(v);
            }
        }
        for part in path.split('.') {
            match curr {
                Value::Object(map) => {
                    curr = map.get(part)?;
                }
                Value::Array(arr) => {
                    if let Ok(idx) = part.parse::<usize>() {
                        curr = arr.get(idx)?;
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        Some(curr)
    }

    pub fn evaluate(metadata: Option<&Value>, filter: Option<&Value>) -> bool {
        Self::evaluate_checked(metadata, filter).unwrap_or(false)
    }

    pub fn evaluate_checked(
        metadata: Option<&Value>,
        filter: Option<&Value>,
    ) -> Result<bool, SutraError> {
        Self::evaluate_with_depth(metadata, filter, 0)
    }

    pub fn evaluate_with_depth(
        metadata: Option<&Value>,
        filter: Option<&Value>,
        depth: usize,
    ) -> Result<bool, SutraError> {
        if depth > MAX_FILTER_DEPTH {
            return Err(SutraError::InvalidQuery(format!(
                "Filter nesting depth exceeds maximum allowed depth of {}",
                MAX_FILTER_DEPTH
            )));
        }
        let filter = match filter {
            Some(f) if !f.is_null() => f,
            _ => return Ok(true),
        };

        let filter_obj = match filter.as_object() {
            Some(obj) if !obj.is_empty() => obj,
            _ => return Ok(true),
        };

        for (key, val) in filter_obj {
            match key.as_str() {
                "$and" => {
                    if let Some(arr) = val.as_array() {
                        for sub in arr {
                            if !Self::evaluate_with_depth(metadata, Some(sub), depth + 1)? {
                                return Ok(false);
                            }
                        }
                    } else {
                        return Ok(false);
                    }
                }
                "$or" => {
                    if let Some(arr) = val.as_array() {
                        let mut any_ok = false;
                        for sub in arr {
                            if Self::evaluate_with_depth(metadata, Some(sub), depth + 1)? {
                                any_ok = true;
                                break;
                            }
                        }
                        if !any_ok {
                            return Ok(false);
                        }
                    } else {
                        return Ok(false);
                    }
                }
                "$not" => {
                    if Self::evaluate_with_depth(metadata, Some(val), depth + 1)? {
                        return Ok(false);
                    }
                }
                k if k.starts_with('$') => {
                    return Err(SutraError::InvalidQuery(format!(
                        "Unknown filter operator '{}'",
                        k
                    )));
                }
                _ => {
                    let field_val = Self::resolve_path(metadata, key);
                    if !Self::match_value_checked(field_val, val)? {
                        return Ok(false);
                    }
                }
            }
        }

        Ok(true)
    }

    pub fn build_mask(metadata_list: &[Value], filter: Option<&Value>) -> Vec<bool> {
        let mut mask = Vec::with_capacity(metadata_list.len());
        for meta in metadata_list {
            mask.push(Self::evaluate(Some(meta), filter));
        }
        mask
    }
}

/// Detects if a filter JSON AST uses complex operators that require full per-document AST inspection
/// (such as $geo_within, $geo_box, $regex, $contains, $all, $size).
pub fn has_complex_operators(filter: &Value) -> bool {
    has_complex_operators_depth(filter, 0)
}

fn has_complex_operators_depth(filter: &Value, depth: usize) -> bool {
    if depth > MAX_FILTER_DEPTH {
        return true;
    }
    match filter {
        Value::Object(map) => {
            for (k, v) in map {
                if k == "$geo_within"
                    || k == "$geo_box"
                    || k == "$regex"
                    || k == "$contains"
                    || k == "$all"
                    || k == "$size"
                {
                    return true;
                }
                if has_complex_operators_depth(v, depth + 1) {
                    return true;
                }
            }
            false
        }
        Value::Array(arr) => arr
            .iter()
            .any(|v| has_complex_operators_depth(v, depth + 1)),
        _ => false,
    }
}

fn compare_values<F>(a: Option<&Value>, b: &Value, op: &F) -> bool
where
    F: Fn(Ordering) -> bool,
{
    match (a, b) {
        (Some(Value::Number(num_a)), Value::Number(num_b)) => {
            cmp_json_numbers(num_a, num_b).is_some_and(op)
        }
        (Some(Value::String(sa)), Value::String(sb)) => {
            if let (Some(ta), Some(tb)) = (parse_iso8601_epoch_ms(sa), parse_iso8601_epoch_ms(sb)) {
                op(ta.cmp(&tb))
            } else {
                false
            }
        }
        (Some(Value::Array(arr)), Value::Number(_)) => {
            arr.iter().any(|item| compare_values(Some(item), b, op))
        }
        (Some(Value::Array(arr)), Value::String(sb)) if parse_iso8601_epoch_ms(sb).is_some() => {
            arr.iter().any(|item| compare_values(Some(item), b, op))
        }
        _ => false,
    }
}

/// Calculates the great-circle Haversine distance in meters between two (lat, lon) coordinates in degrees.
pub fn haversine_distance(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    const EARTH_RADIUS_METERS: f64 = 6_371_000.0;

    let d_lat = (lat2 - lat1).to_radians();
    let d_lon = (lon2 - lon1).to_radians();

    let lat1_rad = lat1.to_radians();
    let lat2_rad = lat2.to_radians();

    let a = ((d_lat / 2.0).sin().powi(2)
        + lat1_rad.cos() * lat2_rad.cos() * (d_lon / 2.0).sin().powi(2))
        .clamp(0.0, 1.0);
    let c = 2.0 * a.sqrt().atan2((1.0 - a).sqrt());

    EARTH_RADIUS_METERS * c
}

/// Extracts (latitude, longitude) from a JSON value.
/// Supports arrays `[lat, lon]` and objects `{"lat": ..., "lon": ...}`.
pub fn extract_lat_lon(val: &Value) -> Option<(f64, f64)> {
    match val {
        Value::Array(arr) if arr.len() >= 2 => {
            let lat = arr[0].as_f64()?;
            let lon = arr[1].as_f64()?;
            Some((lat, lon))
        }
        Value::Object(map) => {
            let lat = map
                .get("lat")
                .or_else(|| map.get("latitude"))
                .and_then(|v| v.as_f64())?;
            let lon = map
                .get("lon")
                .or_else(|| map.get("lng"))
                .or_else(|| map.get("longitude"))
                .and_then(|v| v.as_f64())?;
            Some((lat, lon))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_haversine_distance() {
        // San Francisco (37.7749, -122.4194) to Oakland (37.8044, -122.2712) ~ 13.5 km
        let d = haversine_distance(37.7749, -122.4194, 37.8044, -122.2712);
        assert!((d - 13500.0).abs() < 1000.0);
    }

    #[test]
    fn test_geo_within_filter() {
        let meta = json!({
            "name": "SF Downtown",
            "coords": [37.7749, -122.4194]
        });

        // Filter within 5km of SF center
        let filter_pass = json!({
            "coords": {
                "$geo_within": {
                    "center": [37.7750, -122.4190],
                    "radius_meters": 5000.0
                }
            }
        });
        assert!(FilterEngine::evaluate(Some(&meta), Some(&filter_pass)));

        // Filter within 100m of Oakland (should fail)
        let filter_fail = json!({
            "coords": {
                "$geo_within": {
                    "center": [37.8044, -122.2712],
                    "radius_meters": 100.0
                }
            }
        });
        assert!(!FilterEngine::evaluate(Some(&meta), Some(&filter_fail)));
    }

    #[test]
    fn test_geo_box_filter() {
        let meta = json!({
            "name": "Market St",
            "loc": {"lat": 37.785, "lon": -122.405}
        });

        let box_filter = json!({
            "loc": {
                "$geo_box": {
                    "bottom_left": [37.70, -122.50],
                    "top_right": [37.80, -122.40]
                }
            }
        });
        assert!(FilterEngine::evaluate(Some(&meta), Some(&box_filter)));

        let box_filter_outside = json!({
            "loc": {
                "$geo_box": [38.0, -123.0, 39.0, -122.0]
            }
        });
        assert!(!FilterEngine::evaluate(Some(&meta), Some(&box_filter_outside)));
    }
}
