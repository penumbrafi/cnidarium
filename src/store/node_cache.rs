use std::{
    collections::{HashMap, VecDeque},
    sync::atomic::{AtomicU64, Ordering},
};

use jmt::storage::{Node, NodeKey};
use parking_lot::RwLock;

/// Cache root + top 4 nibble levels of each substore's JMT.
pub(crate) const MAX_CACHED_NIBBLE_DEPTH: usize = 4;
/// Upper bound on total cached nodes across all substores.
pub(crate) const DEFAULT_MAX_CACHED_NODES: usize = 16_384;

struct CacheInner {
    map: HashMap<(String, NodeKey), Node>,
    order: VecDeque<(String, NodeKey)>,
    max_entries: usize,
}

/// Bounded FIFO cache for the hottest top-of-tree JMT nodes.
///
/// Entries are immutable once committed under normal (non-migration) commits
/// because JMT nodes are keyed by `(version, nibble_path)`. On in-place
/// migrations (`perform_migration == true`), [`Storage::commit_batch`] clears
/// this cache atomically after the RocksDB write commits.
pub(crate) struct JmtNodeCache {
    inner: RwLock<CacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl std::fmt::Debug for JmtNodeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JmtNodeCache")
            .field("len", &self.inner.read().map.len())
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .finish()
    }
}

impl Default for JmtNodeCache {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_CACHED_NODES)
    }
}

impl JmtNodeCache {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            inner: RwLock::new(CacheInner {
                map: HashMap::new(),
                order: VecDeque::new(),
                max_entries,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn should_cache(node_key: &NodeKey) -> bool {
        node_key.nibble_path().num_nibbles() <= MAX_CACHED_NIBBLE_DEPTH
    }

    pub(crate) fn get(&self, prefix: &str, node_key: &NodeKey) -> Option<Node> {
        if !Self::should_cache(node_key) {
            return None;
        }
        let guard = self.inner.read();
        let lookup = (prefix.to_owned(), node_key.clone());
        match guard.map.get(&lookup) {
            Some(node) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(node.clone())
            }
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    pub(crate) fn insert(&self, prefix: &str, node_key: NodeKey, node: Node) {
        if !Self::should_cache(&node_key) {
            return;
        }
        let mut guard = self.inner.write();
        if guard.max_entries == 0 {
            return;
        }
        Self::insert_locked(&mut guard, (prefix.to_owned(), node_key), node);
    }

    pub(crate) fn insert_batch(&self, entries: Vec<(String, NodeKey, Node)>) {
        if entries.is_empty() {
            return;
        }
        let mut guard = self.inner.write();
        if guard.max_entries == 0 {
            return;
        }
        for (prefix, node_key, node) in entries {
            if Self::should_cache(&node_key) {
                Self::insert_locked(&mut guard, (prefix, node_key), node);
            }
        }
    }

    fn insert_locked(guard: &mut CacheInner, key: (String, NodeKey), node: Node) {
        if guard.map.insert(key.clone(), node).is_none() {
            guard.order.push_back(key);
            while guard.map.len() > guard.max_entries {
                if let Some(evicted) = guard.order.pop_front() {
                    guard.map.remove(&evicted);
                } else {
                    break;
                }
            }
        }
    }

    pub(crate) fn clear(&self) {
        let mut guard = self.inner.write();
        guard.map.clear();
        guard.order.clear();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner.read().map.len()
    }

    #[cfg(test)]
    pub(crate) fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }
}
