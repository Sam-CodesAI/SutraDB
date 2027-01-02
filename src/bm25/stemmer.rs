//! High-performance linguistic stemmer implementing the Porter algorithm for English,
//! with supplementary phonetic/inflection rules for Spanish, French, and German.
//! Zero external C/Python dependencies, zero heap allocations for ASCII tokens
//! (via stack buffer + `Cow<str>` when unchanged).

use std::borrow::Cow;

/// Stems a single lowercase token based on the specified language.
pub fn stem(word: &str, lang: &str) -> String {
    stem_cow(word, lang).into_owned()
}

/// Zero-copy-friendly variant returning `Cow::Borrowed(word)` when no rule changes `word`.
pub fn stem_cow<'a>(word: &'a str, lang: &str) -> Cow<'a, str> {
    if word.len() <= 2 {
        return Cow::Borrowed(word);
    }

    if lang.eq_ignore_ascii_case("english")
        || lang.eq_ignore_ascii_case("en")
        || lang.eq_ignore_ascii_case("porter")
    {
        stem_english_porter_cow(word)
    } else if lang.eq_ignore_ascii_case("spanish") || lang.eq_ignore_ascii_case("es") {
        stem_spanish_cow(word)
    } else if lang.eq_ignore_ascii_case("french") || lang.eq_ignore_ascii_case("fr") {
        stem_french_cow(word)
    } else if lang.eq_ignore_ascii_case("german") || lang.eq_ignore_ascii_case("de") {
        stem_german_cow(word)
    } else {
        stem_english_porter_cow(word)
    }
}

// ---------------------------------------------------------------------------
// English Porter Stemmer (ASCII byte-slice fast path + non-ASCII fallback)
// ---------------------------------------------------------------------------

#[inline]
fn is_vowel_byte(bytes: &[u8], i: usize) -> bool {
    match bytes[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => true,
        b'y' => {
            if i == 0 {
                false
            } else {
                !is_vowel_byte(bytes, i - 1)
            }
        }
        _ => false,
    }
}

#[inline]
fn measure_bytes(bytes: &[u8]) -> usize {
    let len = bytes.len();
    if len == 0 {
        return 0;
    }
    let mut i = 0;
    while i < len && !is_vowel_byte(bytes, i) {
        i += 1;
    }
    let mut count = 0;
    while i < len {
        while i < len && is_vowel_byte(bytes, i) {
            i += 1;
        }
        if i < len {
            count += 1;
            while i < len && !is_vowel_byte(bytes, i) {
                i += 1;
            }
        }
    }
    count
}

#[inline]
fn contains_vowel_bytes(bytes: &[u8]) -> bool {
    (0..bytes.len()).any(|i| is_vowel_byte(bytes, i))
}

#[inline]
fn ends_double_consonant_bytes(bytes: &[u8]) -> bool {
    let len = bytes.len();
    len >= 2 && bytes[len - 1] == bytes[len - 2] && !is_vowel_byte(bytes, len - 1)
}

#[inline]
fn cvc_bytes(bytes: &[u8], i: usize) -> bool {
    if i < 2 || !is_vowel_byte(bytes, i - 1) || is_vowel_byte(bytes, i) || is_vowel_byte(bytes, i - 2) {
        return false;
    }
    let last = bytes[i];
    last != b'w' && last != b'x' && last != b'y'
}

const STEP2_RULES: [(&str, &str); 20] = [
    ("ational", "ate"),
    ("tional", "tion"),
    ("enci", "ence"),
    ("anci", "ance"),
    ("izer", "ize"),
    ("abli", "able"),
    ("alli", "al"),
    ("entli", "ent"),
    ("eli", "e"),
    ("ousli", "ous"),
    ("ization", "ize"),
    ("ation", "ate"),
    ("ator", "ate"),
    ("alism", "al"),
    ("iveness", "ive"),
    ("fulness", "ful"),
    ("ousness", "ous"),
    ("aliti", "al"),
    ("iviti", "ive"),
    ("biliti", "ble"),
];

const STEP3_RULES: [(&str, &str); 7] = [
    ("icate", "ic"),
    ("ative", ""),
    ("alize", "al"),
    ("iciti", "ic"),
    ("ical", "ic"),
    ("ful", ""),
    ("ness", ""),
];

const STEP4_SUFFIXES: [&str; 18] = [
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
    "ement", "ment", "ent", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
];

fn stem_english_porter_bytes(buf: &mut [u8], mut len: usize) -> usize {
    #[inline]
    fn replace_in_buf(buf: &mut [u8], len: &mut usize, suffix_len: usize, repl: &[u8]) {
        let new_stem = *len - suffix_len;
        buf[new_stem..new_stem + repl.len()].copy_from_slice(repl);
        *len = new_stem + repl.len();
    }

    // Step 1a
    if buf[..len].ends_with(b"sses") {
        replace_in_buf(buf, &mut len, 4, b"ss");
    } else if buf[..len].ends_with(b"ies") {
        replace_in_buf(buf, &mut len, 3, b"i");
    } else if !buf[..len].ends_with(b"ss") && buf[..len].ends_with(b"s") {
        len -= 1;
    }

    // Step 1b
    let mut step1b_extra = false;
    if buf[..len].ends_with(b"eed") {
        let stem_len = len - 3;
        if measure_bytes(&buf[..stem_len]) > 0 {
            len -= 1;
        }
    } else if buf[..len].ends_with(b"ed") {
        let stem_len = len - 2;
        if contains_vowel_bytes(&buf[..stem_len]) {
            len = stem_len;
            step1b_extra = true;
        }
    } else if buf[..len].ends_with(b"ing") {
        let stem_len = len - 3;
        if contains_vowel_bytes(&buf[..stem_len]) {
            len = stem_len;
            step1b_extra = true;
        }
    }

    if step1b_extra {
        if buf[..len].ends_with(b"at")
            || buf[..len].ends_with(b"bl")
            || buf[..len].ends_with(b"iz")
        {
            buf[len] = b'e';
            len += 1;
        } else if ends_double_consonant_bytes(&buf[..len]) {
            let last = buf[len - 1];
            if last != b'l' && last != b's' && last != b'z' {
                len -= 1;
            }
        } else if measure_bytes(&buf[..len]) == 1 && cvc_bytes(&buf[..len], len - 1) {
            buf[len] = b'e';
            len += 1;
        }
    }

    // Step 1c
    if buf[..len].ends_with(b"y") {
        let stem_len = len - 1;
        if contains_vowel_bytes(&buf[..stem_len]) {
            buf[stem_len] = b'i';
        }
    }

    // Step 2
    if len > 2 {
        for (suffix, repl) in STEP2_RULES {
            let sb = suffix.as_bytes();
            if buf[..len].ends_with(sb) {
                let stem_len = len - sb.len();
                if measure_bytes(&buf[..stem_len]) > 0 {
                    replace_in_buf(buf, &mut len, sb.len(), repl.as_bytes());
                }
                break;
            }
        }
    }

    // Step 3
    if len > 2 {
        for (suffix, repl) in STEP3_RULES {
            let sb = suffix.as_bytes();
            if buf[..len].ends_with(sb) {
                let stem_len = len - sb.len();
                if measure_bytes(&buf[..stem_len]) > 0 {
                    replace_in_buf(buf, &mut len, sb.len(), repl.as_bytes());
                }
                break;
            }
        }
    }

    // Step 4
    if len > 3 {
        let mut matched = false;
        for suffix in STEP4_SUFFIXES {
            let sb = suffix.as_bytes();
            if buf[..len].ends_with(sb) {
                let stem_len = len - sb.len();
                if measure_bytes(&buf[..stem_len]) > 1 {
                    len = stem_len;
                }
                matched = true;
                break;
            }
        }
        if !matched && (buf[..len].ends_with(b"sion") || buf[..len].ends_with(b"tion")) {
            let stem_len = len - 3; // Keep the 's' or 't'
            if measure_bytes(&buf[..stem_len]) > 1 {
                len = stem_len;
            }
        }
    }

    // Step 5a & 5b
    if buf[..len].ends_with(b"e") {
        let stem_len = len - 1;
        let m = measure_bytes(&buf[..stem_len]);
        if m > 1 || (m == 1 && !cvc_bytes(&buf[..stem_len], stem_len - 1)) {
            len -= 1;
        }
    }

    if measure_bytes(&buf[..len]) > 1
        && ends_double_consonant_bytes(&buf[..len])
        && buf[len - 1] == b'l'
    {
        len -= 1;
    }

    len
}

pub fn stem_english_porter(word: &str) -> String {
    stem_english_porter_cow(word).into_owned()
}

pub fn stem_english_porter_cow(word: &str) -> Cow<'_, str> {
    if word.len() <= 2 {
        return Cow::Borrowed(word);
    }

    if word.is_ascii() {
        let orig = word.as_bytes();
        // Every Porter rule produces output length <= input length, so stack buffer never overflows.
        if orig.len() <= 64 {
            let mut stack = [0u8; 64];
            stack[..orig.len()].copy_from_slice(orig);
            let out_len = stem_english_porter_bytes(&mut stack, orig.len());
            if &stack[..out_len] == orig {
                return Cow::Borrowed(word);
            }
            // Input was pure ASCII and all replacements are ASCII bytes.
            let out = std::str::from_utf8(&stack[..out_len])
                .expect("ASCII Porter stemmer always yields valid UTF-8");
            return Cow::Owned(out.to_string());
        }
        let mut heap = orig.to_vec();
        let out_len = stem_english_porter_bytes(&mut heap, orig.len());
        if &heap[..out_len] == orig {
            return Cow::Borrowed(word);
        }
        heap.truncate(out_len);
        return Cow::Owned(
            String::from_utf8(heap).expect("ASCII Porter stemmer always yields valid UTF-8"),
        );
    }

    Cow::Owned(stem_english_porter_chars(word))
}

#[inline]
fn is_vowel(chars: &[char], i: usize) -> bool {
    match chars[i] {
        'a' | 'e' | 'i' | 'o' | 'u' => true,
        'y' => {
            if i == 0 {
                false
            } else {
                !is_vowel(chars, i - 1)
            }
        }
        _ => false,
    }
}

fn measure(chars: &[char]) -> usize {
    let len = chars.len();
    if len == 0 {
        return 0;
    }
    let mut i = 0;
    while i < len && !is_vowel(chars, i) {
        i += 1;
    }
    let mut count = 0;
    while i < len {
        while i < len && is_vowel(chars, i) {
            i += 1;
        }
        if i < len {
            count += 1;
            while i < len && !is_vowel(chars, i) {
                i += 1;
            }
        }
    }
    count
}

fn contains_vowel(chars: &[char]) -> bool {
    (0..chars.len()).any(|i| is_vowel(chars, i))
}

fn ends_double_consonant(chars: &[char]) -> bool {
    let len = chars.len();
    len >= 2 && chars[len - 1] == chars[len - 2] && !is_vowel(chars, len - 1)
}

fn cvc(chars: &[char], i: usize) -> bool {
    if i < 2 || !is_vowel(chars, i - 1) || is_vowel(chars, i) || is_vowel(chars, i - 2) {
        return false;
    }
    let last = chars[i];
    last != 'w' && last != 'x' && last != 'y'
}

fn stem_english_porter_chars(word: &str) -> String {
    let mut chars: Vec<char> = word.chars().collect();
    if chars.len() <= 2 {
        return word.to_string();
    }

    // Step 1a
    if ends_with(&chars, "sses") {
        replace_suffix(&mut chars, 4, "ss");
    } else if ends_with(&chars, "ies") {
        replace_suffix(&mut chars, 3, "i");
    } else if !ends_with(&chars, "ss") && ends_with(&chars, "s") {
        chars.pop();
    }

    // Step 1b
    let mut step1b_extra = false;
    if ends_with(&chars, "eed") {
        let stem_len = chars.len() - 3;
        if measure(&chars[..stem_len]) > 0 {
            chars.pop();
        }
    } else if ends_with(&chars, "ed") {
        let stem_len = chars.len() - 2;
        if contains_vowel(&chars[..stem_len]) {
            chars.truncate(stem_len);
            step1b_extra = true;
        }
    } else if ends_with(&chars, "ing") {
        let stem_len = chars.len() - 3;
        if contains_vowel(&chars[..stem_len]) {
            chars.truncate(stem_len);
            step1b_extra = true;
        }
    }

    if step1b_extra {
        if ends_with(&chars, "at") || ends_with(&chars, "bl") || ends_with(&chars, "iz") {
            chars.push('e');
        } else if ends_double_consonant(&chars) {
            let last = *chars.last().unwrap();
            if last != 'l' && last != 's' && last != 'z' {
                chars.pop();
            }
        } else if measure(&chars) == 1 && cvc(&chars, chars.len() - 1) {
            chars.push('e');
        }
    }

    // Step 1c
    if ends_with(&chars, "y") {
        let stem_len = chars.len() - 1;
        if contains_vowel(&chars[..stem_len]) {
            chars[stem_len] = 'i';
        }
    }

    // Step 2
    if chars.len() > 2 {
        for (suffix, repl) in STEP2_RULES {
            if ends_with(&chars, suffix) {
                let stem_len = chars.len() - suffix.len();
                if measure(&chars[..stem_len]) > 0 {
                    replace_suffix(&mut chars, suffix.len(), repl);
                }
                break;
            }
        }
    }

    // Step 3
    if chars.len() > 2 {
        for (suffix, repl) in STEP3_RULES {
            if ends_with(&chars, suffix) {
                let stem_len = chars.len() - suffix.len();
                if measure(&chars[..stem_len]) > 0 {
                    replace_suffix(&mut chars, suffix.len(), repl);
                }
                break;
            }
        }
    }

    // Step 4
    if chars.len() > 3 {
        let mut matched = false;
        for suffix in STEP4_SUFFIXES {
            if ends_with(&chars, suffix) {
                let stem_len = chars.len() - suffix.len();
                if measure(&chars[..stem_len]) > 1 {
                    chars.truncate(stem_len);
                }
                matched = true;
                break;
            }
        }
        if !matched && (ends_with(&chars, "sion") || ends_with(&chars, "tion")) {
            let stem_len = chars.len() - 3; // Keep the 's' or 't'
            if measure(&chars[..stem_len]) > 1 {
                chars.truncate(stem_len);
            }
        }
    }

    // Step 5a & 5b
    if ends_with(&chars, "e") {
        let stem_len = chars.len() - 1;
        let m = measure(&chars[..stem_len]);
        if m > 1 || (m == 1 && !cvc(&chars, stem_len - 1)) {
            chars.pop();
        }
    }

    if measure(&chars) > 1 && ends_double_consonant(&chars) && *chars.last().unwrap() == 'l' {
        chars.pop();
    }

    chars.into_iter().collect()
}

// ---------------------------------------------------------------------------
// Multi-lingual Stemming Heuristics (Spanish, French, German)
// ---------------------------------------------------------------------------

#[inline]
fn strip_first_suffix<'a>(word: &'a str, suffixes: &[&str]) -> Cow<'a, str> {
    for suffix in suffixes {
        if word.ends_with(suffix) && word.len() > suffix.len() + 3 {
            return Cow::Borrowed(&word[..word.len() - suffix.len()]);
        }
    }
    Cow::Borrowed(word)
}

fn stem_spanish_cow(word: &str) -> Cow<'_, str> {
    const SUFFIXES: [&str; 40] = [
        "amientos", "imientos", "amiento", "imiento", "izaciones", "ización", "izacion",
        "aciones", "ación", "acion", "amente", "mente", "adoras", "adores", "adora", "ador",
        "idades", "idad", "ancias", "ancia", "encias", "encia",
        "iendo", "ando", "ieron", "aron", "aste", "iste", "emos", "imos",
        "ada", "ado", "ida", "ido", "ar", "er", "ir", "as", "es", "os",
    ];
    strip_first_suffix(word, &SUFFIXES)
}

fn stem_french_cow(word: &str) -> Cow<'_, str> {
    const SUFFIXES: [&str; 40] = [
        "issements", "issement", "isations", "isation", "atrices", "ateurs", "atrice", "ateur",
        "ations", "ation", "ements", "ement", "ismes", "isme", "istes", "iste",
        "antes", "ante", "ants", "ant", "euses", "euse", "able", "ible",
        "îtes", "âtes", "rent", "ions", "erie", "era", "ez", "ent", "ais", "ait",
        "er", "ir", "ée", "és", "ées", "é",
    ];
    strip_first_suffix(word, &SUFFIXES)
}

fn stem_german_cow(word: &str) -> Cow<'_, str> {
    const SUFFIXES: [&str; 23] = [
        "schaften", "schaft", "heiten", "heit", "keiten", "keit",
        "ungen", "ung", "ieren", "ierend", "ierte", "iert",
        "innen", "isch", "lich", "ende", "end", "ern", "est", "en", "er", "es", "em",
    ];
    strip_first_suffix(word, &SUFFIXES)
}

// ---------------------------------------------------------------------------
// Helpers (allocation-free)
// ---------------------------------------------------------------------------

#[inline]
fn ends_with(chars: &[char], suffix: &str) -> bool {
    let mut ci = chars.iter().rev();
    for sc in suffix.chars().rev() {
        if ci.next().copied() != Some(sc) {
            return false;
        }
    }
    true
}

#[inline]
fn replace_suffix(chars: &mut Vec<char>, suffix_len: usize, replacement: &str) {
    chars.truncate(chars.len() - suffix_len);
    chars.extend(replacement.chars());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_english_porter_stemmer() {
        assert_eq!(stem("connecting", "english"), "connect");
        assert_eq!(stem("connection", "english"), "connect");
        assert_eq!(stem("connections", "english"), "connect");
        assert_eq!(stem("microservices", "english"), "microservic");
        assert_eq!(stem("deploying", "english"), "deploi");
        assert_eq!(stem("relational", "english"), "relat");
        assert_eq!(stem("optimization", "english"), "optim");
        assert_eq!(stem("happy", "english"), "happi");
        assert_eq!(stem("cats", "english"), "cat");
    }

    #[test]
    fn test_multilingual_stemmers() {
        assert_eq!(stem("optimizacion", "spanish"), "optim");
        assert_eq!(stem("desarrollando", "spanish"), "desarroll");
        assert_eq!(stem("deploiement", "french"), "deploi");
        assert_eq!(stem("optimisation", "french"), "optim");
        assert_eq!(stem("optimierung", "german"), "optimier");
        assert_eq!(stem("verbindung", "german"), "verbind");
    }

    #[test]
    fn test_ascii_fast_path_matches_char_reference() {
        let long_word = format!("{}connections", "super".repeat(16)); // > 64 bytes ASCII
        let vectors = [
            "", "a", "is", "caresses", "ponies", "ties", "caress", "cats",
            "feed", "agreed", "plastered", "bled", "motoring", "sing",
            "conflated", "troubled", "sized", "hopping", "tanned", "falling",
            "hissing", "fizzed", "failing", "filing", "happy", "sky",
            "relational", "conditional", "rational", "valenci", "hesitanci",
            "digitizer", "conformabli", "radicalli", "differentli", "vileli",
            "analogousli", "vietnamization", "predication", "operator",
            "feudalism", "decisiveness", "hopefulness", "callousness",
            "formaliti", "sensitiviti", "sensibiliti", "triplicate", "formative",
            "formalize", "electriciti", "electrical", "hopeful", "goodness",
            "revival", "allowance", "inference", "airliner", "gyroscopic",
            "adjustable", "defensible", "irritant", "replacement", "adjustment",
            "dependent", "adoption", "homologou", "communism", "activate",
            "angulariti", "homologous", "effective", "bowdlerize", "probate",
            "rate", "cease", "controll", "roll", "vec_f32", "rust_2027",
            "hnsw_ef_construction", "café", "naïve", "über", "データ",
            long_word.as_str(),
        ];

        for w in vectors {
            let fast = stem_english_porter_cow(w);
            let reference = stem_english_porter_chars(w);
            assert_eq!(fast.as_ref(), reference, "mismatch on token {:?}", w);
        }

        // Unchanged ASCII token must borrow without allocating.
        assert!(matches!(stem_english_porter_cow("rust"), Cow::Borrowed("rust")));
        assert!(matches!(stem_cow("connect", "english"), Cow::Borrowed("connect")));
        assert!(matches!(stem_cow("optimizacion", "spanish"), Cow::Borrowed("optim")));
        assert!(matches!(stem_cow("deploiement", "french"), Cow::Borrowed("deploi")));
        assert!(matches!(stem_cow("optimierung", "german"), Cow::Borrowed("optimier")));
        assert_eq!(stem("optimización", "spanish"), "optim");
    }
}
