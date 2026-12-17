//! Direct zero-allocation reader for PostgreSQL `numeric[]` (NumericShort / NumericLong base-10000).
//! Reuses the proven shihu fast-path layout with automatic fallback to `numeric_float8`.

use crate::stats::{check_finite_f64, check_same_len};
use pgrx::pg_sys;
use pgrx::prelude::*;
use pgrx::varlena::{vardata_any, varsize_any, varsize_any_exhdr};

const NUMERIC_SIGN_MASK: u16 = 0xC000;
const NUMERIC_NEG: u16 = 0x4000;
const NUMERIC_SHORT: u16 = 0x8000;
const NUMERIC_SPECIAL: u16 = 0xC000;

const NUMERIC_SHORT_SIGN_MASK: u16 = 0x2000;
const NUMERIC_SHORT_WEIGHT_SIGN_MASK: u16 = 0x0040;
const NUMERIC_SHORT_WEIGHT_MASK: u16 = 0x003F;

const POW10000_F64: [f64; 14] = [
    1e-24, 1e-20, 1e-16, 1e-12, 1e-8, 1e-4,
    1.0,
    1e4, 1e8, 1e12, 1e16, 1e20, 1e24, 1e28,
];

#[inline]
fn maxalign(len: usize) -> usize {
    const ALIGN: usize = 8;
    (len + ALIGN - 1) & !(ALIGN - 1)
}

#[inline]
fn intalign_ptr(ptr: *const u8) -> *const u8 {
    unsafe {
        if *ptr != 0 {
            ptr
        } else {
            let addr = ptr as usize;
            ((addr + 3) & !3) as *const u8
        }
    }
}

#[inline]
unsafe fn varlena_to_f64_fast(vptr: *const pg_sys::varlena) -> f64 {
    let first_byte = *(vptr as *const u8);
    let is_external = first_byte == 0x01;
    let is_compressed = (first_byte & 0x03) == 0x02;

    let (actual_ptr, owned_detoast) = if is_external || is_compressed {
        let det = pg_sys::pg_detoast_datum_packed(vptr as *mut pg_sys::varlena);
        let owned = if det != vptr as *mut pg_sys::varlena { Some(det) } else { None };
        (det as *const pg_sys::varlena, owned)
    } else {
        (vptr, None)
    };

    let data = vardata_any(actual_ptr) as *const u8;
    let len = varsize_any_exhdr(actual_ptr);
    let buf = core::slice::from_raw_parts(data, len);
    let n_header = u16::from_ne_bytes([buf[0], buf[1]]);
    let sign_bits = n_header & NUMERIC_SIGN_MASK;

    if sign_bits == NUMERIC_SPECIAL {
        if let Some(p) = owned_detoast {
            pg_sys::pfree(p as *mut core::ffi::c_void);
        }
        ereport!(
            PgLogLevel::ERROR,
            PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE,
            "heixiong does not accept NaN or Infinity values in numeric[] statistics",
            "Filter out NaN/Infinity values before calling heixiong_* functions."
        );
    }

    let (neg, weight, digits) = if sign_bits == NUMERIC_SHORT {
        let neg = (n_header & NUMERIC_SHORT_SIGN_MASK) != 0;
        let raw_w = (n_header & NUMERIC_SHORT_WEIGHT_MASK) as i32;
        let weight = if (n_header & NUMERIC_SHORT_WEIGHT_SIGN_MASK) != 0 {
            raw_w - 64
        } else {
            raw_w
        };
        (neg, weight, &buf[2..])
    } else {
        let neg = sign_bits == NUMERIC_NEG;
        let weight = i16::from_ne_bytes([buf[2], buf[3]]) as i32;
        (neg, weight, &buf[4..])
    };

    let ndigits = digits.len() / 2;
    let res = if ndigits == 0 {
        0.0f64
    } else if ndigits <= 4 && (-6..=7).contains(&(weight - (ndigits as i32 - 1))) && (-6..=7).contains(&weight) {
        let mut acc = 0.0f64;
        for i in 0..ndigits {
            let d = i16::from_ne_bytes([digits[2 * i], digits[2 * i + 1]]) as f64;
            acc = acc * 10000.0 + d;
        }
        let scale_idx = (weight - (ndigits as i32 - 1) + 6) as usize;
        let val = acc * POW10000_F64[scale_idx];
        if neg { -val } else { val }
    } else {
        let datum = pg_sys::Datum::from(actual_ptr as usize);
        let f = pgrx::direct_function_call::<f64>(pg_sys::numeric_float8, &[Some(datum)])
            .unwrap_or_else(|| {
                ereport!(
                    PgLogLevel::ERROR,
                    PgSqlErrorCode::ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
                    "numeric value out of float8 range"
                );
                unreachable!()
            });
        check_finite_f64(f)
    };

    if let Some(p) = owned_detoast {
        pg_sys::pfree(p as *mut core::ffi::c_void);
    }
    res
}

fn for_each_numeric_elem(
    arr: Array<AnyNumeric>,
    mut f: impl FnMut(Option<*const pg_sys::varlena>),
) {
    let arr_ptr = arr.into_array_type();
    if arr_ptr.is_null() { return; }
    unsafe {
        let ndim = (*arr_ptr).ndim;
        if ndim <= 0 { return; }
        let base = arr_ptr as *const u8;
        let dims_ptr = base.add(core::mem::size_of::<pg_sys::ArrayType>()) as *const i32;
        let nitems = pg_sys::ArrayGetNItems(ndim, dims_ptr as *mut i32) as usize;
        if nitems == 0 { return; }
        let dataoffset = (*arr_ptr).dataoffset;
        let has_nulls = dataoffset != 0;
        let nullbitmap = if has_nulls {
            base.add(core::mem::size_of::<pg_sys::ArrayType>() + 2 * (ndim as usize) * core::mem::size_of::<i32>())
        } else {
            core::ptr::null()
        };
        let mut ptr = if has_nulls {
            base.add(dataoffset as usize)
        } else {
            let overhead = maxalign(
                core::mem::size_of::<pg_sys::ArrayType>() + 2 * (ndim as usize) * core::mem::size_of::<i32>(),
            );
            base.add(overhead)
        };

        for i in 0..nitems {
            if has_nulls {
                let byte = *nullbitmap.add(i >> 3);
                if (byte & (1u8 << (i & 7))) == 0 {
                    f(None);
                    continue;
                }
            }
            ptr = intalign_ptr(ptr);
            let vptr = ptr as *const pg_sys::varlena;
            let sz = varsize_any(vptr);
            f(Some(vptr));
            ptr = ptr.add(sz);
        }
    }
}

pub fn collect_opt_f64_numeric(arr: Array<AnyNumeric>) -> Vec<Option<f64>> {
    let mut out = Vec::with_capacity(arr.len());
    for_each_numeric_elem(arr, |elem| {
        out.push(elem.map(|vptr| unsafe { varlena_to_f64_fast(vptr) }));
    });
    out
}

pub fn collect_nonnull_f64_numeric(arr: Array<AnyNumeric>) -> Vec<f64> {
    let mut out = Vec::with_capacity(arr.len());
    for_each_numeric_elem(arr, |elem| {
        if let Some(vptr) = elem {
            out.push(unsafe { varlena_to_f64_fast(vptr) });
        }
    });
    out
}

pub fn collect_paired_f64_numeric(
    x: Array<AnyNumeric>,
    y: Array<AnyNumeric>,
    fn_name: &str,
) -> (Vec<f64>, Vec<f64>) {
    let vx = collect_opt_f64_numeric(x);
    let vy = collect_opt_f64_numeric(y);
    check_same_len(vx.len(), vy.len(), fn_name);
    let mut ox = Vec::with_capacity(vx.len());
    let mut oy = Vec::with_capacity(vy.len());
    for i in 0..vx.len() {
        if let (Some(a), Some(b)) = (vx[i], vy[i]) {
            ox.push(a);
            oy.push(b);
        }
    }
    (ox, oy)
}
