//! Values of one borrowed module that the receipt checks would otherwise compute again and again.
//!
//! A scope is entered with a shared borrow of a module and ends with its guard, so the module cannot change while
//! its scope is open. Inside it the module's Debug fingerprint is computed once, and the expression types of each of
//! its functions are resolved once. Every value is the one the unscoped code computes; outside a scope nothing is kept.
use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;

type Types = Rc<Result<naga::front::Typifier, String>>;

struct Entry {
    token: u64,
    module: *const naga::Module,
    identity: Option<String>,
    types: Vec<(*const naga::Function, Types)>,
}

thread_local! {
    /// The open scopes of this thread, and the number of scopes it has opened.
    static OPEN: RefCell<(u64, Vec<Entry>)> = const { RefCell::new((0, Vec::new())) };
}

/// An open scope of one module. The pointers kept for it are compared, never read.
pub(super) struct ModuleScope<'a> {
    token: u64,
    module: PhantomData<&'a naga::Module>,
}

impl<'a> ModuleScope<'a> {
    pub(super) fn enter(module: &'a naga::Module) -> Self {
        let token = OPEN.with(|open| {
            let mut open = open.borrow_mut();
            open.0 += 1;
            let token = open.0;
            open.1.push(Entry {
                token,
                module: std::ptr::from_ref(module),
                identity: None,
                types: Vec::new(),
            });
            token
        });
        Self {
            token,
            module: PhantomData,
        }
    }
}

impl Drop for ModuleScope<'_> {
    fn drop(&mut self) {
        // A guard dropped while the thread's values are torn down has nothing left to remove.
        let closed = OPEN.try_with(|open| {
            let mut open = open.borrow_mut();
            let at = open.1.iter().position(|e| e.token == self.token);
            at.map(|at| open.1.remove(at))
        });
        drop(closed);
    }
}

/// `crate::source_hash` with the same text: the hex digits come from a table, not from one formatted string per byte.
pub(super) fn hash_text(bytes: &[u8]) -> String {
    use sha2::Digest;
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha2::Sha256::digest(bytes);
    let mut out = String::with_capacity(7 + 64);
    out.push_str("sha256:");
    for byte in digest {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 15)]));
    }
    out
}

/// The fingerprint of `module`: `compute`'s value, computed once while a scope of this module is open.
pub(super) fn identity(module: &naga::Module, compute: impl FnOnce() -> String) -> String {
    let (scoped, known) = OPEN.with(|open| {
        let open = open.borrow();
        let mut scoped = false;
        for e in open.1.iter().filter(|e| std::ptr::eq(e.module, module)) {
            scoped = true;
            if let Some(id) = &e.identity {
                return (true, Some(id.clone()));
            }
        }
        (scoped, None)
    });
    if let Some(id) = known {
        return id;
    }
    let id = compute();
    if scoped {
        OPEN.with(|open| {
            for e in open.borrow_mut().1.iter_mut().filter(|e| std::ptr::eq(e.module, module)) {
                e.identity = Some(id.clone());
            }
        });
    }
    id
}

/// Runs `check` with the expression types of `f`, or returns the resolver's error: what a new typifier grown to
/// `first` gives, since it resolves the whole arena of `f` whichever expression is asked for. The types are resolved
/// once per function while a scope of `m` is open and `f` is one of the functions of `m`.
pub(super) fn with_types<R>(
    m: &naga::Module,
    f: &naga::Function,
    first: naga::Handle<naga::Expression>,
    check: impl FnOnce(&naga::front::Typifier) -> Result<R, String>,
) -> Result<R, String> {
    let kept = OPEN.with(|open| {
        let mut open = open.borrow_mut();
        let entry = open.1.iter_mut().find(|e| std::ptr::eq(e.module, m))?;
        if let Some((_, types)) = entry.types.iter().find(|(p, _)| std::ptr::eq(*p, f)) {
            return Some(types.clone());
        }
        if !owns(m, f) {
            return None;
        }
        let types: Types = Rc::new(resolve(m, f, first));
        entry.types.push((std::ptr::from_ref(f), types.clone()));
        Some(types)
    });
    match kept {
        Some(types) => match &*types {
            Ok(t) => check(t),
            Err(e) => Err(e.clone()),
        },
        None => check(&resolve(m, f, first)?),
    }
}

fn resolve(
    m: &naga::Module,
    f: &naga::Function,
    first: naga::Handle<naga::Expression>,
) -> Result<naga::front::Typifier, String> {
    let mut t = naga::front::Typifier::new();
    let ctx = naga::proc::ResolveContext::with_locals(m, &f.local_variables, &f.arguments);
    t.grow(first, &f.expressions, &ctx).map_err(|e| e.to_string())?;
    Ok(t)
}

fn owns(m: &naga::Module, f: &naga::Function) -> bool {
    m.entry_points.iter().any(|e| std::ptr::eq(&e.function, f))
        || m.functions.iter().any(|(_, g)| std::ptr::eq(g, f))
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_table_digits_are_the_digits_of_source_hash() {
        let all: Vec<u8> = (0..=255).collect();
        for bytes in [&b""[..], b"a", &all] {
            assert_eq!(super::hash_text(bytes), crate::source_hash(bytes));
        }
    }
}
