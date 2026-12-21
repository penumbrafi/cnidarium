use std::{path::PathBuf, sync::Arc};

use anyhow::{bail, ensure, Result};
use parking_lot::RwLock;
use rocksdb::{BlockBasedOptions, ColumnFamilyDescriptor, DBCompressionType, Options, SliceTransform, DB};
use std::collections::HashMap;
use tokio::sync::watch;
use tracing::Span;

use crate::{
    cache::Cache,
    snapshot::Snapshot,
    store::{
        multistore::{self, MultistoreConfig},
        node_cache::JmtNodeCache,
        substore::{
            SubstoreConfig, SubstoreSnapshot, SubstoreStorage, STORAGE_LAYOUT_KEY,
            STORAGE_LAYOUT_LATEST_ONLY,
        },
    },
};
use crate::{snapshot_cache::SnapshotCache, StagedWriteBatch, StateDelta};

mod temp;
pub use temp::TempStorage;

/// A handle for a storage instance, backed by RocksDB.
///
/// The handle is cheaply clonable; all clones share the same backing data store.
#[derive(Clone)]
pub struct Storage(Arc<Inner>);

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage").finish_non_exhaustive()
    }
}

/// Controls how many historical JMT versions [`Storage`] retains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RetentionPolicy {
    /// Keep all historical JMT versions forever (archive / indexer nodes).
    #[default]
    Archive,
    /// Retain the most recent `u64` historical JMT versions per substore and
    /// prune older stale JMT nodes and superseded value rows online during
    /// commit. Non-verifiable data (e.g. `compactblock/*`) is never pruned.
    KeepVersions(u64),
    /// NOMT-style unversioned in-place JMT storage: `cf_jmt` is keyed by
    /// `nibble_path` only and `cf_jmt_values` by `KeyHash` only (overwriting
    /// in place on every commit with zero stale index, zero versioned node
    /// bloat, and zero range tombstones). Produces bit-identical `RootHash`
    /// and ICS-23 proofs. Non-verifiable data (`compactblock/*`) is never pruned.
    LatestOnly,
}

// A private inner element to prevent the `TreeWriter` implementation
// from leaking outside of this crate.
struct Inner {
    dispatcher_tx: watch::Sender<(Snapshot, (jmt::Version, Arc<Cache>))>,
    snapshot_rx: watch::Receiver<Snapshot>,
    changes_rx: watch::Receiver<(jmt::Version, Arc<Cache>)>,
    snapshots: RwLock<SnapshotCache>,
    multistore_config: MultistoreConfig,
    retention: RetentionPolicy,
    node_cache: Arc<JmtNodeCache>,
    /// A handle to the dispatcher task.
    /// This is used by `Storage::release` to wait for the task to terminate.
    jh_dispatcher: Option<tokio::task::JoinHandle<()>>,
    db: Arc<DB>,
}

impl Storage {
    /// Loads a storage instance from the given path, initializing it if necessary,
    /// with the default [`RetentionPolicy::Archive`].
    pub async fn load(path: PathBuf, default_prefixes: Vec<String>) -> Result<Self> {
        Self::load_with_retention(path, default_prefixes, RetentionPolicy::Archive).await
    }

    /// Loads a storage instance from the given path with the specified [`RetentionPolicy`].
    pub async fn load_with_retention(
        path: PathBuf,
        default_prefixes: Vec<String>,
        retention: RetentionPolicy,
    ) -> Result<Self> {
        let span = Span::current();
        let db_path = path.clone();
        // initializing main storage instance.
        let prefixes = tokio::task::spawn_blocking(move || {
            span.in_scope(|| {
                let mut opts = Options::default();
                opts.create_if_missing(true);
                opts.create_missing_column_families(true);
                tracing::info!(?path, "opening rocksdb config column");

                // Hack(erwan): RocksDB requires us to specify all the column families
                // that we want to use upfront. This is problematic when we are initializing
                // a new database, because the call to `DBCommon<T>::list_cf` will fail
                // if the database manifest is not found. To work around this, we ignore
                // the error and assume that the database is empty.
                // Tracked in: https://github.com/rust-rocksdb/rust-rocksdb/issues/608
                let mut columns = DB::list_cf(&opts, path.clone()).unwrap_or_default();
                if columns.is_empty() {
                    columns.push("config".to_string());
                }

                let db = DB::open_cf(&opts, path, columns).expect("can open database");
                let cf_config = db
                    .cf_handle("config")
                    .expect("config column family is created if missing");
                let config_iter = db.iterator_cf(cf_config, rocksdb::IteratorMode::Start);
                let mut prefixes = Vec::new();
                tracing::info!("reading prefixes from config column family");
                for i in config_iter {
                    let (key, _) = i.expect("can read from iterator");
                    // Reserved metadata keys (layout marker, in-place versions) start with NUL.
                    if key.first() == Some(&0u8) {
                        continue;
                    }
                    prefixes.push(String::from_utf8(key.to_vec()).expect("prefix is utf8"));
                }

                for prefix in default_prefixes {
                    if !prefixes.contains(&prefix) {
                        db.put_cf(cf_config, prefix.as_bytes(), b"")
                            .expect("can write to db");
                        prefixes.push(prefix);
                    }
                }

                std::mem::drop(db);
                prefixes
            })
        })
        .await?;

        Storage::init_with_retention(db_path, prefixes, retention).await
    }

    /// Initializes a new storage instance at the given path with [`RetentionPolicy::Archive`].
    /// Takes a list of default prefixes to initialize the storage configuration with.
    /// Here is a high-level overview of the initialization process:
    /// 1. Create a new RocksDB instance at the given path.
    /// 2. Read the prefix list and create a [`SubstoreConfig`] for each prefix.
    /// 3. Create a new [`MultistoreConfig`] from supplied prefixes.
    /// 4. Initialize the substore cache with the latest version of each substore.
    /// 5. Spawn a dispatcher task that forwards new snapshots to subscribers.
    pub async fn init(path: PathBuf, prefixes: Vec<String>) -> Result<Self> {
        Self::init_with_retention(path, prefixes, RetentionPolicy::Archive).await
    }

    /// Initializes a new storage instance at the given path with the specified [`RetentionPolicy`].
    pub async fn init_with_retention(
        path: PathBuf,
        prefixes: Vec<String>,
        retention: RetentionPolicy,
    ) -> Result<Self> {
        let span = Span::current();

        tokio::task
            ::spawn_blocking(move || {
                span.in_scope(|| {
                    let mut substore_configs = Vec::new();
                    tracing::info!("initializing global store config");
                    let main_store = Arc::new(SubstoreConfig::new(""));
                    for substore_prefix in prefixes {
                        tracing::info!(prefix = ?substore_prefix, "creating substore config for prefix");
                        if substore_prefix.is_empty() {
                            bail!("the empty prefix is reserved")
                        }
                        substore_configs.push(Arc::new(SubstoreConfig::new(substore_prefix)));
                    }

                    let multistore_config = MultistoreConfig {
                        main_store: main_store.clone(),
                        substores: substore_configs.clone(),
                    };

                    let mut substore_columns: Vec<&String> = substore_configs
                        .iter()
                        .flat_map(|config| config.columns())
                        .collect();
                    let mut columns: Vec<&String> = main_store.columns().collect();
                    columns.append(&mut substore_columns);

                    tracing::info!(?path, ?retention, "opening rocksdb");
                    let cf_config_string = "config".to_string();
                    // RocksDB setup: define options, collect all the columns, and open the database.
                    // Each substore defines a prefix and its own set of columns.
                    // See [`crate::store::SubstoreConfig`] for more details.
                    let mut opts = Options::default();
                    opts.create_if_missing(true);
                    opts.create_missing_column_families(true);
                    let existing_cfs = DB::list_cf(&opts, path.clone()).unwrap_or_default();
                    let need_stale_cf = |cf_name: &str| {
                        matches!(retention, RetentionPolicy::KeepVersions(_))
                            || existing_cfs.iter().any(|c| c == cf_name)
                    };
                    let mut owned_columns: Vec<String> = columns.into_iter().cloned().collect();
                    if need_stale_cf(main_store.cf_jmt_stale_name()) {
                        owned_columns.push(main_store.cf_jmt_stale_name().to_string());
                    }
                    for substore_config in &substore_configs {
                        if need_stale_cf(substore_config.cf_jmt_stale_name()) {
                            owned_columns.push(substore_config.cf_jmt_stale_name().to_string());
                        }
                    }
                    owned_columns.push(cf_config_string);

                    let (db_opts, descriptors) =
                        build_rocksdb_options_and_descriptors(&owned_columns);
                    let db = DB::open_cf_descriptors(&db_opts, path, descriptors)?;
                    let shared_db = Arc::new(db);
                    let node_cache = Arc::new(JmtNodeCache::default());
                    let in_place = matches!(retention, RetentionPolicy::LatestOnly);

                    // Fail-closed layout guard between versioned and in-place DBs.
                    {
                        let cf_config = shared_db
                            .cf_handle("config")
                            .expect("config column family must exist");
                        let existing_layout = shared_db.get_cf(cf_config, STORAGE_LAYOUT_KEY)?;
                        let is_latest_only_db =
                            existing_layout.as_deref() == Some(STORAGE_LAYOUT_LATEST_ONLY);
                        if is_latest_only_db && !in_place {
                            bail!(
                                "database was initialized with RetentionPolicy::LatestOnly \
                                 (in-place layout) and cannot be opened in versioned mode"
                            );
                        }
                        if !is_latest_only_db && in_place {
                            let cf_jmt = main_store.cf_jmt(&shared_db);
                            let mut iter = shared_db.raw_iterator_cf(cf_jmt);
                            iter.seek_to_first();
                            if iter.valid() {
                                bail!(
                                    "database uses versioned JMT layout and cannot be opened in \
                                     RetentionPolicy::LatestOnly mode directly"
                                );
                            }
                            shared_db.put_cf(
                                cf_config,
                                STORAGE_LAYOUT_KEY,
                                STORAGE_LAYOUT_LATEST_ONLY,
                            )?;
                        }
                    }

                    // Initialize the substore cache with the latest version of each substore.
                    // Note: for compatibility reasons with Tendermint/CometBFT, we set the "pre-genesis"
                    // jmt version to be u64::MAX, corresponding to -1 mod 2^64.
                    let jmt_version = if in_place {
                        main_store.latest_version_in_place_from_db(&shared_db)?
                    } else {
                        main_store.latest_version_from_db(&shared_db)?
                    }
                    .unwrap_or(u64::MAX);

                    let mut multistore_cache =
                        multistore::MultistoreCache::from_config(multistore_config.clone());

                    for substore_config in substore_configs {
                        let substore_version = if in_place {
                            substore_config.latest_version_in_place_from_db(&shared_db)?
                        } else {
                            substore_config.latest_version_from_db(&shared_db)?
                        }
                        .unwrap_or(u64::MAX);

                        multistore_cache.set_version(substore_config.clone(), substore_version);
                        tracing::debug!(
                            substore_prefix = ?substore_config.prefix,
                            ?substore_version,
                            "initializing substore"
                        );
                    }

                    multistore_cache.set_version(main_store, jmt_version);
                    tracing::debug!(?jmt_version, "initializing main store");

                    let latest_snapshot = Snapshot::new_with_node_cache(
                        shared_db.clone(),
                        jmt_version,
                        multistore_cache,
                        node_cache.clone(),
                        in_place,
                    );

                    // A concurrent-safe ring buffer of the latest 10 snapshots.
                    let snapshots = RwLock::new(SnapshotCache::new(latest_snapshot.clone(), 10));

                    // Setup a dispatcher task that acts as an intermediary between the storage
                    // and the rest of the system. Its purpose is to forward new snapshots to
                    // subscribers.
                    //
                    // If we were to send snapshots directly to subscribers, a slow subscriber could
                    // hold a lock on the watch channel for too long, and block the consensus-critical
                    // commit logic, which needs to acquire a write lock on the watch channel.
                    //
                    // Instead, we "proxy" through a dispatcher task that copies values from one 
                    // channel to the other, ensuring that if an API consumer misuses the watch 
                    // channels, it will only affect other subscribers, not the commit logic.

                    let (snapshot_tx, snapshot_rx) = watch::channel(latest_snapshot.clone());
                    // Note: this will never be seen by consumers, since we mark the current value as seen
                    // before returning the receiver.
                    let dummy_cache = (u64::MAX, Arc::new(Cache::default()));
                    let (changes_tx, changes_rx) = watch::channel(dummy_cache.clone());
                    let (tx_dispatcher, mut rx_dispatcher) = watch::channel((latest_snapshot, dummy_cache));

                    let jh_dispatcher = tokio::spawn(async move {
                        tracing::info!("snapshot dispatcher task has started");
                        // If the sender is dropped, the task will terminate.
                        while rx_dispatcher.changed().await.is_ok() {
                            tracing::debug!("dispatcher has received a new snapshot");
                            let (snapshot, changes) = rx_dispatcher.borrow_and_update().clone();
                            // [`watch::Sender<T>::send`] only returns an error if there are no
                            // receivers, so we can safely ignore the result here.
                            let _ = snapshot_tx.send(snapshot);
                            let _ = changes_tx.send(changes);
                        }
                        tracing::info!("dispatcher task has terminated")
                    });

                    Ok(Self(Arc::new(Inner {
                        // We don't need to wrap the task in a `CancelOnDrop<T>` because
                        // the task will stop when the sender is dropped. However, certain
                        // test scenarios require us to wait that all resources are released.
                        jh_dispatcher: Some(jh_dispatcher),
                        dispatcher_tx: tx_dispatcher,
                        snapshot_rx,
                        changes_rx,
                        multistore_config,
                        retention,
                        node_cache,
                        snapshots,
                        db: shared_db,
                    })))
                })
            })
            .await?
    }

    /// Returns the configured [`RetentionPolicy`] for this storage instance.
    pub fn retention_policy(&self) -> RetentionPolicy {
        self.0.retention
    }

    /// Returns the latest version (block height) of the tree recorded by the
    /// `Storage`.
    ///
    /// If the tree is empty and has not been initialized, returns `u64::MAX`.
    pub fn latest_version(&self) -> jmt::Version {
        self.latest_snapshot().version()
    }

    /// Returns a [`watch::Receiver`] that can be used to subscribe to new state versions.
    pub fn subscribe(&self) -> watch::Receiver<Snapshot> {
        let mut rx = self.0.snapshot_rx.clone();
        // Mark the current value as seen, so that the user of the receiver
        // will only be notified of *subsequent* values.
        rx.borrow_and_update();
        rx
    }

    /// Returns a [`watch::Receiver`] that can be used to subscribe to state changes.
    pub fn subscribe_changes(&self) -> watch::Receiver<(jmt::Version, Arc<Cache>)> {
        let mut rx = self.0.changes_rx.clone();
        // Mark the current value as seen, so that the user of the receiver
        // will only be notified of *subsequent* values.
        rx.borrow_and_update();
        rx
    }

    /// Returns a new [`Snapshot`] on top of the latest version of the tree.
    pub fn latest_snapshot(&self) -> Snapshot {
        self.0.snapshots.read().latest()
    }

    /// Fetches the [`Snapshot`] corresponding to the supplied `jmt::Version` from
    /// the [`SnapshotCache`]. Returns `None` if no match was found.
    pub fn snapshot(&self, version: jmt::Version) -> Option<Snapshot> {
        self.0.snapshots.read().get(version)
    }

    /// Prepares a commit for the provided [`StateDelta`], returning a [`StagedWriteBatch`].
    /// The batch can be committed to the database using the [`Storage::commit_batch`] method.
    pub async fn prepare_commit(&self, delta: StateDelta<Snapshot>) -> Result<StagedWriteBatch> {
        // Extract the snapshot and the changes from the state delta
        let (snapshot, changes) = delta.flatten();
        let prev_snapshot_version = snapshot.version();

        // We use wrapping_add here so that we can write `new_version = 0` by
        // overflowing `PRE_GENESIS_VERSION`.
        let prev_storage_version = self.latest_version();
        let next_storage_version = prev_storage_version.wrapping_add(1);
        tracing::debug!(prev_storage_version, next_storage_version);

        ensure!(
            prev_storage_version == prev_snapshot_version,
            "trying to prepare a commit for a delta forked from version {}, but the latest version is {}",
            prev_snapshot_version,
            prev_storage_version
        );

        self.prepare_commit_inner(snapshot, changes, next_storage_version, false)
            .await
    }

    async fn prepare_commit_inner(
        &self,
        snapshot: Snapshot,
        cache: Cache,
        version: jmt::Version,
        perform_migration: bool,
    ) -> Result<StagedWriteBatch> {
        tracing::debug!(new_jmt_version = ?version, "preparing to commit state delta");
        // Save a copy of the changes to send to subscribers later.
        let changes = Arc::new(cache.clone_changes());

        let mut changes_by_substore = cache.shard_by_prefix(&self.0.multistore_config);
        #[allow(clippy::disallowed_types)]
        let mut substore_roots = HashMap::new();
        let mut multistore_versions =
            multistore::MultistoreCache::from_config(self.0.multistore_config.clone());

        let db = self.0.db.clone();
        let rocksdb_snapshot = snapshot.0.snapshot.clone();

        let mut new_versions = vec![];

        // We use a single write batch to commit all the substores at once. Each task will append
        // its own changes to the batch, and we will commit it at the end.
        let mut write_batch = rocksdb::WriteBatch::default();
        let mut cached_nodes = Vec::new();

        //  Note(erwan): Here, we spawn a commit task for each substore.
        //  The substore keyspaces are disjoint, so conceptually it is
        //  fine to rewrite it using a [`tokio::task::JoinSet`].
        //  The reason this isn't done is because `rocksdb::WriteBatch`
        //  is _not_ thread-safe.
        //
        //  This means that to spin-up N tasks, we would need to use a
        //  single batch wrapped in a mutex, or use N batches, and find
        //  a way to commit to them atomically. This isn't supported by
        //  RocksDB which leaves one option: to iterate over each entry
        //  in each batch, and merge them together. At this point, this
        //  is probably not worth it.
        //
        //  Another option is to trade atomicity for parallelism by producing
        //  N batches, and committing them in distinct atomic writes. This is
        //  potentially faster, but it is also more dangerous, because if one
        //  of the writes fails, we are left with a partially committed state.
        //
        //  The current implementation leans on the fact that the number of
        //  substores is small, and that the synchronization overhead of a joinset
        //  would exceed its benefits. This works well for now.
        let in_place = matches!(self.0.retention, RetentionPolicy::LatestOnly);
        let prev_main_version = snapshot.version();
        for config in self.0.multistore_config.iter() {
            tracing::debug!(substore_prefix = ?config.prefix, "processing substore");
            // If the substore is empty, we need to fetch its initialized version from the cache.
            let old_substore_version = if in_place {
                config.latest_version_in_place_from_snapshot(&db, &rocksdb_snapshot)?
            } else {
                config.latest_version_from_snapshot(&db, &rocksdb_snapshot)?
            }
            .unwrap_or_else(|| {
                tracing::debug!("substore is empty, fetching initialized version from cache");
                snapshot
                    .substore_version(config)
                    .expect("prefix should be initialized")
            });

            let Some(changeset) = changes_by_substore.remove(config) else {
                tracing::debug!(prefix = config.prefix, "no changes for substore, skipping");
                multistore_versions.set_version(config.clone(), old_substore_version);
                continue;
            };

            let new_version = if perform_migration {
                old_substore_version
            } else {
                old_substore_version.wrapping_add(1)
            };
            new_versions.push(new_version);
            let substore_snapshot = SubstoreSnapshot {
                config: config.clone(),
                rocksdb_snapshot: rocksdb_snapshot.clone(),
                version: new_version,
                committed_version: old_substore_version,
                in_place,
                db: db.clone(),
                node_cache: Some(self.0.node_cache.clone()),
            };

            let substore_storage = SubstoreStorage { substore_snapshot };

            // Commit the substore and collect its root hash
            let (root_hash, substore_batch, mut substore_cached_nodes) = substore_storage
                .commit(
                    changeset,
                    write_batch,
                    new_version,
                    perform_migration,
                    self.0.retention,
                )
                .await?;
            write_batch = substore_batch;
            cached_nodes.append(&mut substore_cached_nodes);

            tracing::debug!(
                ?root_hash,
                prefix = config.prefix,
                ?version,
                "added substore to write batch"
            );
            substore_roots.insert(config.clone(), (root_hash, new_version));

            tracing::debug!(
                ?root_hash,
                prefix = ?config.prefix,
                ?new_version,
                "updating substore version"
            );
            multistore_versions.set_version(config.clone(), new_version);
        }

        // Add substore roots to the main store changeset
        let main_store_config = self.0.multistore_config.main_store.clone();
        let mut main_store_changes = changes_by_substore
            .remove(&main_store_config)
            .unwrap_or_else(|| {
                tracing::debug!("no changes for main store, creating empty changeset");
                Cache::default()
            });

        for (config, (root_hash, _)) in substore_roots.iter() {
            main_store_changes
                .unwritten_changes
                .insert(config.prefix.to_string(), Some(root_hash.0.to_vec()));
        }

        // Commit the main store and collect the global root hash
        let main_store_snapshot = SubstoreSnapshot {
            config: main_store_config.clone(),
            rocksdb_snapshot: snapshot.0.snapshot.clone(),
            version,
            committed_version: prev_main_version,
            in_place,
            db: self.0.db.clone(),
            node_cache: Some(self.0.node_cache.clone()),
        };

        let main_store_storage = SubstoreStorage {
            substore_snapshot: main_store_snapshot,
        };

        let (global_root_hash, write_batch, mut main_cached_nodes) = main_store_storage
            .commit(
                main_store_changes,
                write_batch,
                version,
                perform_migration,
                self.0.retention,
            )
            .await?;
        cached_nodes.append(&mut main_cached_nodes);
        tracing::debug!(
            ?global_root_hash,
            ?version,
            "added main store to write batch"
        );

        tracing::debug!(?global_root_hash, version = ?version, "updating main store version");
        let main_store_config = self.0.multistore_config.main_store.clone();
        multistore_versions.set_version(main_store_config, version);

        Ok(StagedWriteBatch {
            write_batch,
            version,
            multistore_versions,
            root_hash: global_root_hash,
            substore_roots,
            perform_migration,
            changes,
            cached_nodes,
        })
    }

    /// Commits the provided [`StateDelta`] to persistent storage as the latest
    /// version of the chain state.
    pub async fn commit(&self, delta: StateDelta<Snapshot>) -> Result<crate::RootHash> {
        let batch = self.prepare_commit(delta).await?;
        self.commit_batch(batch)
    }

    /// Commits the supplied [`StagedWriteBatch`] to persistent storage.
    ///
    /// # Migrations
    /// In the case of chain state migrations we need to commit the new state
    /// without incrementing the version. If `perform_migration` is `true` the
    /// snapshot will _not_ be written to the snapshot cache, and no subscribers
    /// will be notified. Substore versions will not be updated.
    pub fn commit_batch(&self, batch: StagedWriteBatch) -> Result<crate::RootHash> {
        let StagedWriteBatch {
            write_batch,
            version,
            multistore_versions,
            root_hash: global_root_hash,
            substore_roots,
            perform_migration,
            changes,
            cached_nodes,
        } = batch;

        let db = self.0.db.clone();

        // check that the version of the batch being committed is the correct next version
        let old_version = self.latest_version();
        let expected_new_version = if perform_migration {
            old_version
        } else {
            old_version.wrapping_add(1)
        };

        ensure!(
            expected_new_version == version,
            "new version mismatch: expected {} but got {}",
            expected_new_version,
            version
        );

        // also check that each of the substore versions are the correct next version
        let snapshot = self.latest_snapshot();

        // Warning: we MUST check version coherence for **every** substore.
        // These checks are a second line of defense. They must consider
        // the case when two deltas effect distinct substores.
        //
        // version: (m,   ss_1, ss_2)
        // D_0:     (_,      1,    0) <- initial state
        // D_1:     (A,      1,    1) <- multiwrite to ss_1 AND ss_2
        // D_1*:    (A,      1,    0) <- isolate write to ss_1
        //
        // A comprehensive check lets us catch the stale write D_1* even if
        // locally it does not directly effect the second substore at all.
        // And even if the main version check passes (spuriously, or because of
        // a migration).
        for (substore_config, new_version) in &multistore_versions.substores {
            if substore_config.prefix.is_empty() {
                // this is the main store, ignore
                continue;
            }

            let old_substore_version = snapshot
                .substore_version(substore_config)
                .expect("substores must be initialized at startup");

            // if the substore exists in `substore_roots`, there have been updates to the substore.
            // if `perform_migration` is false and there are updates, the next version should be previous + 1.
            // otherwise, the version should remain the same.
            let expected_substore_version =
                if substore_roots.get(substore_config).is_some() && !perform_migration {
                    old_substore_version.wrapping_add(1)
                } else {
                    old_substore_version
                };

            ensure!(
                expected_substore_version == *new_version,
                "substore new version mismatch for substore with prefix {}: expected {} but got {}",
                substore_config.prefix,
                expected_substore_version,
                new_version
            );
        }

        tracing::debug!(new_jmt_version = ?batch.version, "committing batch to db");

        db.write(write_batch).expect("can write to db");
        tracing::debug!(
            ?global_root_hash,
            ?version,
            "committed main store and substores to db"
        );

        // An in-place commit rewrites data *at* the current version. Every
        // snapshot in the cache pins a RocksDB snapshot taken before that write,
        // so they no longer describe the database. They have to be discarded, or
        // the next `latest_snapshot()` hands out a pre-commit view: writing the
        // following block from it rebuilds the JMT on the pre-commit tree and
        // silently reverts part of the migration in the merkle tree while the
        // value column family keeps the migrated values. That is exactly what
        // happened to `penumbra-1` at the 12598601 restart fork, where three
        // keys ended up with a leaf committing to their pre-migration value.
        //
        // Subscribers are still not notified: the version has not changed, and
        // an in-place commit only ever runs offline, in a migration.
        let in_place = matches!(self.0.retention, RetentionPolicy::LatestOnly);
        if perform_migration {
            tracing::debug!("refreshing snapshot cache after in-place commit");
            self.0.node_cache.clear();
            let latest_snapshot = Snapshot::new_with_node_cache(
                db.clone(),
                version,
                multistore_versions,
                self.0.node_cache.clone(),
                in_place,
            );
            self.0.snapshots.write().reset(latest_snapshot);
            return Ok(global_root_hash);
        }

        // If we're not performing a migration, we should update the snapshot cache
        {
            tracing::debug!("updating snapshot cache");

            self.0.node_cache.insert_batch(cached_nodes);
            let latest_snapshot = Snapshot::new_with_node_cache(
                db.clone(),
                version,
                multistore_versions,
                self.0.node_cache.clone(),
                in_place,
            );
            // Obtain a write lock to the snapshot cache, and push the latest snapshot
            // available. The lock guard is implicitly dropped immediately.
            self.0
                .snapshots
                .write()
                .try_push(latest_snapshot.clone())
                .expect("should process snapshots with consecutive jmt versions");

            tracing::debug!(?version, "dispatching snapshot");

            // Send fails if the channel is closed (i.e., if there are no receivers);
            // in this case, we should ignore the error, we have no one to notify.
            let _ = self
                .0
                .dispatcher_tx
                .send((latest_snapshot, (version, changes)));
        }

        Ok(global_root_hash)
    }

    #[cfg(feature = "migration")]
    /// Commit the provided [`StateDelta`] to persistent storage without increasing the version
    /// of the chain state, and skips the snapshot cache update.
    pub async fn commit_in_place(&self, delta: StateDelta<Snapshot>) -> Result<crate::RootHash> {
        let (snapshot, changes) = delta.flatten();
        let old_version = self.latest_version();
        let batch = self
            .prepare_commit_inner(snapshot, changes, old_version, true)
            .await?;
        self.commit_batch(batch)
    }

    /// Returns the internal handle to RocksDB, this is useful to test adjacent storage crates
    /// or perform advanced operations like copying column families during migrations.
    pub fn db(&self) -> Arc<DB> {
        self.0.db.clone()
    }

    /// Shuts down the database and the dispatcher task, and waits for all resources to be reclaimed.
    /// Panics if there are still outstanding references to the `Inner` storage.
    pub async fn release(mut self) {
        if let Some(inner) = Arc::get_mut(&mut self.0) {
            inner.shutdown().await;
            inner.snapshots.write().clear();
            // `Inner` is dropped once the call completes.
        } else {
            panic!("Unable to get mutable reference to Inner");
        }
    }
}

impl Inner {
    pub(crate) async fn shutdown(&mut self) {
        if let Some(jh) = self.jh_dispatcher.take() {
            jh.abort();
            let _ = jh.await;
        }
    }
}

/// Shared LRU block cache size across all RocksDB column families (128 MiB, lazy).
const ROCKSDB_BLOCK_CACHE_BYTES: usize = 128 * 1024 * 1024;

/// Builds tuned RocksDB DB options and per-column-family descriptors.
///
/// Tuning choices (100% on-disk compatible with existing databases):
/// - Shared 128 MiB LRU block cache with L0 filter/index pinning.
/// - 10-bit bloom filters on point-lookup CFs (`-jmt`, `-jmt-values`, `-jmt-keys`,
///   `-jmt-keys-by-keyhash`, `-nonverifiable`).
/// - 32-byte fixed prefix extractor on `*-jmt-values` (matching `KeyHash || BE(version)`).
/// - LZ4 compression for hot SSTs + Zstd for bottommost SSTs on data CFs.
/// - Dynamic level bytes + sized write buffers + bounded background jobs so
///   online `delete_range_cf` tombstones compact away cleanly.
fn build_rocksdb_options_and_descriptors(
    owned_columns: &[String],
) -> (Options, Vec<ColumnFamilyDescriptor>) {
    let block_cache = rocksdb::Cache::new_lru_cache(ROCKSDB_BLOCK_CACHE_BYTES);
    let bg_jobs = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8) as i32)
        .unwrap_or(4);

    let mut db_opts = Options::default();
    db_opts.create_if_missing(true);
    db_opts.create_missing_column_families(true);
    db_opts.set_max_background_jobs(bg_jobs);
    db_opts.set_level_compaction_dynamic_level_bytes(true);

    let descriptors = owned_columns
        .iter()
        .map(|cf_name| {
            let is_stale = cf_name.ends_with("-jmt-stale");
            let is_config = cf_name == "config";
            let is_main_store = cf_name.starts_with("substore--") && !is_stale;
            let is_values = cf_name.ends_with("-jmt-values");
            let use_bloom = !is_stale && !is_config;
            let use_zstd_bottom = !is_stale && !is_config;

            let mut cf_opts = Options::default();
            cf_opts.set_compression_type(DBCompressionType::Lz4);
            if use_zstd_bottom {
                cf_opts.set_bottommost_compression_type(DBCompressionType::Zstd);
            }
            cf_opts.set_level_compaction_dynamic_level_bytes(true);

            let write_buf_bytes = if is_main_store {
                32 * 1024 * 1024
            } else if is_stale || is_config {
                4 * 1024 * 1024
            } else {
                8 * 1024 * 1024
            };
            cf_opts.set_write_buffer_size(write_buf_bytes);

            let mut block_opts = BlockBasedOptions::default();
            block_opts.set_block_cache(&block_cache);
            if use_bloom {
                block_opts.set_bloom_filter(10.0, false);
                block_opts.set_cache_index_and_filter_blocks(true);
                block_opts.set_pin_l0_filter_and_index_blocks_in_cache(true);
            }
            if is_values {
                cf_opts.set_prefix_extractor(SliceTransform::create_fixed_prefix(32));
                block_opts.set_whole_key_filtering(true);
            }
            cf_opts.set_block_based_table_factory(&block_opts);

            ColumnFamilyDescriptor::new(cf_name.as_str(), cf_opts)
        })
        .collect();

    (db_opts, descriptors)
}

#[cfg(test)]
impl Storage {
    pub(crate) fn node_cache(&self) -> &JmtNodeCache {
        &self.0.node_cache
    }
}
