use crate::*;
use futures::StreamExt;
use rocksdb::{Options, DB};

fn count_cf_entries(db: &DB, cf_name: &str) -> u64 {
    let Some(cf) = db.cf_handle(cf_name) else {
        return 0;
    };
    let mut count = 0u64;
    let mut iter = db.raw_iterator_cf(cf);
    iter.seek_to_first();
    while iter.valid() {
        count += 1;
        iter.next();
    }
    count
}

fn value_row_count_for_key(db: &DB, cf_name: &str, key: &[u8]) -> u64 {
    let Some(cf) = db.cf_handle(cf_name) else {
        return 0;
    };
    let key_hash = jmt::KeyHash::with::<sha2::Sha256>(key);
    let mut count = 0u64;
    let mut iter = db.raw_iterator_cf(cf);
    let mut lower = Vec::with_capacity(40);
    lower.extend_from_slice(&key_hash.0);
    lower.extend_from_slice(&0u64.to_be_bytes());
    iter.seek(&lower);
    while iter.valid() {
        if let Some(k) = iter.key() {
            if k.len() == 40 && k[0..32] == key_hash.0 {
                count += 1;
                iter.next();
                continue;
            }
        }
        break;
    }
    count
}

/// Apply one deterministic version of inserts, updates, deletes, and re-inserts.
fn apply_step(delta: &mut StateDelta<Snapshot>, step: u64) {
    let k_hot = format!("hot/{}", step % 8);
    delta.put_raw(k_hot, format!("v-{step}").into_bytes());

    let k_warm = format!("warm/{}", (step * 3) % 16);
    delta.put_raw(k_warm, format!("w-{step}").into_bytes());

    // Delete & periodically re-insert ephemeral keys.
    if step % 3 == 0 {
        delta.put_raw(
            format!("eph/{}", step / 3),
            format!("e-{step}").into_bytes(),
        );
    }
    if step >= 6 && step % 3 == 2 {
        delta.delete(format!("eph/{}", (step - 6) / 3));
    }

    // Re-insert a previously deleted key.
    if step == 30 {
        delta.delete("cycle/reinsert".to_string());
    } else if step == 35 || step == 50 || step == 80 {
        delta.put_raw(
            "cycle/reinsert".to_string(),
            format!("reinserted-{step}").into_bytes(),
        );
    } else if step == 60 {
        delta.delete("cycle/reinsert".to_string());
    } else if step < 30 && step % 4 == 0 {
        delta.put_raw(
            "cycle/reinsert".to_string(),
            format!("init-{step}").into_bytes(),
        );
    }

    // Byte-keyed verifiable state check (non-UTF-8 key).
    delta.put_raw_bytes(vec![0xff, 0x00, (step % 4) as u8], vec![step as u8]);
}

#[tokio::test]
async fn online_pruning_matches_archive_root_hash() -> anyhow::Result<()> {
    let archive = TempStorage::new_with_retention(RetentionPolicy::Archive).await?;
    let keep5 = TempStorage::new_with_retention(RetentionPolicy::KeepVersions(5)).await?;
    let keep0 = TempStorage::new_with_retention(RetentionPolicy::KeepVersions(0)).await?;

    for step in 0u64..120 {
        let mut d_a = StateDelta::new(archive.latest_snapshot());
        let mut d_5 = StateDelta::new(keep5.latest_snapshot());
        let mut d_0 = StateDelta::new(keep0.latest_snapshot());
        apply_step(&mut d_a, step);
        apply_step(&mut d_5, step);
        apply_step(&mut d_0, step);

        let r_a = archive.commit(d_a).await?;
        let r_5 = keep5.commit(d_5).await?;
        let r_0 = keep0.commit(d_0).await?;

        assert_eq!(r_a, r_5, "root hash mismatch for KeepVersions(5) at {step}");
        assert_eq!(r_a, r_0, "root hash mismatch for KeepVersions(0) at {step}");
    }

    // Verify all reads, prefix scans, and ICS23 proofs match identically.
    let s_a = archive.latest_snapshot();
    let s_5 = keep5.latest_snapshot();
    let s_0 = keep0.latest_snapshot();

    for key in ["hot/0", "hot/7", "warm/3", "cycle/reinsert", "eph/0", "eph/39"] {
        assert_eq!(s_a.get_raw(key).await?, s_5.get_raw(key).await?);
        assert_eq!(s_a.get_raw(key).await?, s_0.get_raw(key).await?);
    }

    let p_a: Vec<_> = s_a.prefix_raw("hot/").collect().await;
    let p_5: Vec<_> = s_5.prefix_raw("hot/").collect().await;
    let p_0: Vec<_> = s_0.prefix_raw("hot/").collect().await;
    assert_eq!(p_a.len(), 8);
    assert_eq!(
        p_a.into_iter().collect::<anyhow::Result<Vec<_>>>()?,
        p_5.into_iter().collect::<anyhow::Result<Vec<_>>>()?
    );
    assert_eq!(
        s_a.prefix_raw("hot/")
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<anyhow::Result<Vec<_>>>()?,
        p_0.into_iter().collect::<anyhow::Result<Vec<_>>>()?
    );

    // Existence & non-existence proofs.
    let (val_5, proof_5) = s_5.get_with_proof(b"hot/3".to_vec()).await?;
    assert!(val_5.is_some());
    assert!(!proof_5.proofs.is_empty());
    let (val_missing, proof_missing) = s_0.get_with_proof(b"eph/0".to_vec()).await?;
    assert!(val_missing.is_none());
    assert!(!proof_missing.proofs.is_empty());

    Ok(())
}

#[tokio::test]
async fn online_pruning_bounds_disk_entries() -> anyhow::Result<()> {
    let archive = TempStorage::new_with_retention(RetentionPolicy::Archive).await?;
    let pruned = TempStorage::new_with_retention(RetentionPolicy::KeepVersions(5)).await?;

    for step in 0u64..150 {
        let mut d_a = StateDelta::new(archive.latest_snapshot());
        let mut d_p = StateDelta::new(pruned.latest_snapshot());
        for i in 0..16 {
            let key = format!("k/{i:02}");
            let val = format!("val-{step}-{i}").into_bytes();
            d_a.put_raw(key.clone(), val.clone());
            d_p.put_raw(key, val);
        }
        if step == 10 {
            d_a.put_raw("temp/del".to_string(), b"hello".to_vec());
            d_p.put_raw("temp/del".to_string(), b"hello".to_vec());
        } else if step == 15 {
            d_a.delete("temp/del".to_string());
            d_p.delete("temp/del".to_string());
        }
        archive.commit(d_a).await?;
        pruned.commit(d_p).await?;
    }

    let a_db = archive.db();
    let p_db = pruned.db();

    let a_jmt = count_cf_entries(&a_db, "substore--jmt");
    let p_jmt = count_cf_entries(&p_db, "substore--jmt");
    let a_vals = count_cf_entries(&a_db, "substore--jmt-values");
    let p_vals = count_cf_entries(&p_db, "substore--jmt-values");
    let p_stale = count_cf_entries(&p_db, "substore--jmt-stale");

    assert!(
        p_jmt * 5 < a_jmt,
        "expected pruned jmt ({p_jmt}) to be < 1/5 of archive ({a_jmt})"
    );
    assert!(
        p_vals * 5 < a_vals,
        "expected pruned jmt-values ({p_vals}) to be < 1/5 of archive ({a_vals})"
    );
    assert!(
        p_stale < 250,
        "expected bounded stale index, got {p_stale}"
    );
    assert_eq!(
        value_row_count_for_key(&p_db, "substore--jmt-values", b"temp/del"),
        0,
        "deleted key should have 0 rows in jmt-values after retention window"
    );

    Ok(())
}

#[tokio::test]
async fn online_pruning_preserves_pinned_snapshot() -> anyhow::Result<()> {
    let storage = TempStorage::new_with_retention(RetentionPolicy::KeepVersions(2)).await?;

    let mut pinned = None;
    let mut pinned_root = None;
    for step in 0u64..50 {
        let mut d = StateDelta::new(storage.latest_snapshot());
        for i in 0..8 {
            d.put_raw(format!("pin/{i}"), format!("v{step}-{i}").into_bytes());
        }
        if step == 30 {
            d.delete("pin/0".to_string());
            d.delete("pin/1".to_string());
        }
        let root = storage.commit(d).await?;
        if step == 10 {
            pinned = Some(storage.latest_snapshot());
            pinned_root = Some(root);
        }
    }

    let snap_v10 = pinned.expect("snapshot captured at v10");
    assert_eq!(snap_v10.version(), 10);
    assert_eq!(snap_v10.root_hash().await?, pinned_root.expect("root at v10"));
    for i in 0..8 {
        assert_eq!(
            snap_v10.get_raw(&format!("pin/{i}")).await?,
            Some(format!("v10-{i}").into_bytes())
        );
    }

    Ok(())
}

#[tokio::test]
async fn online_pruning_reopen_and_mode_transitions() -> anyhow::Result<()> {
    // 1. Fresh Archive DB must NOT create substore--jmt-stale.
    let archive_dir = tempfile::tempdir()?;
    {
        let s = Storage::load(archive_dir.path().to_owned(), vec![]).await?;
        let mut d = StateDelta::new(s.latest_snapshot());
        d.put_raw("a".to_string(), b"1".to_vec());
        s.commit(d).await?;
        s.release().await;
    }
    let cfs = DB::list_cf(&Options::default(), archive_dir.path())?;
    assert!(
        !cfs.iter().any(|c| c == "substore--jmt-stale"),
        "Archive DB unexpectedly created substore--jmt-stale: {cfs:?}"
    );

    // 2. KeepVersions(5) -> reopen KeepVersions(5) -> Archive -> KeepVersions(2).
    let dir = tempfile::tempdir()?;
    let mut expected_root = RootHash([0u8; 32]);
    {
        let s = Storage::load_with_retention(
            dir.path().to_owned(),
            vec![],
            RetentionPolicy::KeepVersions(5),
        )
        .await?;
        for step in 0u64..30 {
            let mut d = StateDelta::new(s.latest_snapshot());
            d.put_raw("m".to_string(), format!("{step}").into_bytes());
            expected_root = s.commit(d).await?;
        }
        s.release().await;
    }

    {
        let s = Storage::load_with_retention(
            dir.path().to_owned(),
            vec![],
            RetentionPolicy::KeepVersions(5),
        )
        .await?;
        assert_eq!(s.latest_version(), 29);
        assert_eq!(s.latest_snapshot().root_hash().await?, expected_root);
        for step in 30u64..50 {
            let mut d = StateDelta::new(s.latest_snapshot());
            d.put_raw("m".to_string(), format!("{step}").into_bytes());
            expected_root = s.commit(d).await?;
        }
        s.release().await;
    }

    // Reopen as Archive (must still open existing substore--jmt-stale cleanly).
    {
        let s = Storage::load_with_retention(
            dir.path().to_owned(),
            vec![],
            RetentionPolicy::Archive,
        )
        .await?;
        assert_eq!(s.latest_version(), 49);
        assert_eq!(s.latest_snapshot().root_hash().await?, expected_root);
        for step in 50u64..60 {
            let mut d = StateDelta::new(s.latest_snapshot());
            d.put_raw("m".to_string(), format!("{step}").into_bytes());
            expected_root = s.commit(d).await?;
        }
        s.release().await;
    }

    // Reopen as KeepVersions(2) and drain smoothly.
    {
        let s = Storage::load_with_retention(
            dir.path().to_owned(),
            vec![],
            RetentionPolicy::KeepVersions(2),
        )
        .await?;
        assert_eq!(s.latest_version(), 59);
        assert_eq!(s.latest_snapshot().root_hash().await?, expected_root);
        for step in 60u64..70 {
            let mut d = StateDelta::new(s.latest_snapshot());
            d.put_raw("m".to_string(), format!("{step}").into_bytes());
            expected_root = s.commit(d).await?;
        }
        assert_eq!(s.latest_version(), 69);
        assert_eq!(s.latest_snapshot().root_hash().await?, expected_root);
        s.release().await;
    }

    Ok(())
}

#[tokio::test]
async fn online_pruning_substores_and_nonverifiable() -> anyhow::Result<()> {
    let prefixes = vec!["ibc".to_string()];
    let archive =
        TempStorage::new_with_prefixes_and_retention(prefixes.clone(), RetentionPolicy::Archive)
            .await?;
    let pruned =
        TempStorage::new_with_prefixes_and_retention(prefixes, RetentionPolicy::KeepVersions(4))
            .await?;

    for step in 0u64..60 {
        let mut d_a = StateDelta::new(archive.latest_snapshot());
        let mut d_p = StateDelta::new(pruned.latest_snapshot());

        d_a.put_raw("main/tick".to_string(), format!("{step}").into_bytes());
        d_p.put_raw("main/tick".to_string(), format!("{step}").into_bytes());

        if step % 5 == 0 {
            d_a.put_raw("ibc/client/0".to_string(), format!("c-{step}").into_bytes());
            d_p.put_raw("ibc/client/0".to_string(), format!("c-{step}").into_bytes());
        }

        d_a.nonverifiable_put_raw(
            format!("compactblock/{step:06}").into_bytes(),
            format!("cb-{step}").into_bytes(),
        );
        d_p.nonverifiable_put_raw(
            format!("compactblock/{step:06}").into_bytes(),
            format!("cb-{step}").into_bytes(),
        );

        let r_a = archive.commit(d_a).await?;
        let r_p = pruned.commit(d_p).await?;
        assert_eq!(r_a, r_p, "root hash mismatch at step {step}");
    }

    let s_p = pruned.latest_snapshot();
    assert_eq!(s_p.get_raw("main/tick").await?, Some(b"59".to_vec()));
    assert_eq!(s_p.get_raw("ibc/client/0").await?, Some(b"c-55".to_vec()));
    for step in 0u64..60 {
        let key = format!("compactblock/{step:06}");
        assert_eq!(
            s_p.nonverifiable_get_raw(key.as_bytes()).await?,
            Some(format!("cb-{step}").into_bytes()),
            "nonverifiable entry {key} must never be pruned"
        );
    }

    let ibc_vals = count_cf_entries(&pruned.db(), "substore-ibc-jmt-values");
    assert!(
        ibc_vals <= 6,
        "expected ibc substore values to be pruned, got {ibc_vals}"
    );

    Ok(())
}

#[tokio::test]
async fn online_pruning_upgrades_legacy_archive_without_stall() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let mut expected_root = RootHash([0u8; 32]);

    // Write 200 versions of a hot key in Archive mode (no stale index).
    {
        let s = Storage::load(dir.path().to_owned(), vec![]).await?;
        for step in 0u64..200 {
            let mut d = StateDelta::new(s.latest_snapshot());
            d.put_raw("legacy/hot".to_string(), format!("v-{step}").into_bytes());
            expected_root = s.commit(d).await?;
        }
        assert_eq!(
            value_row_count_for_key(&s.db(), "substore--jmt-values", b"legacy/hot"),
            200
        );
        s.release().await;
    }

    // Reopen in KeepVersions(5) and commit 10 more versions; the first range tombstone
    // drops all 200 superseded rows in O(1) without scanning them.
    {
        let s = Storage::load_with_retention(
            dir.path().to_owned(),
            vec![],
            RetentionPolicy::KeepVersions(5),
        )
        .await?;
        assert_eq!(s.latest_snapshot().root_hash().await?, expected_root);
        for step in 200u64..210 {
            let mut d = StateDelta::new(s.latest_snapshot());
            d.put_raw("legacy/hot".to_string(), format!("v-{step}").into_bytes());
            expected_root = s.commit(d).await?;
        }
        assert_eq!(s.latest_snapshot().root_hash().await?, expected_root);
        assert_eq!(
            s.latest_snapshot().get_raw("legacy/hot").await?,
            Some(b"v-209".to_vec())
        );
        let rows = value_row_count_for_key(&s.db(), "substore--jmt-values", b"legacy/hot");
        assert!(
            rows <= 6,
            "expected legacy hot key rows to drop <= 6 via O(1) delete_range_cf, got {rows}"
        );
        s.release().await;
    }

    Ok(())
}

#[derive(Clone, Debug)]
enum FuzzOp {
    PutUtf8(u8, u64),
    DeleteUtf8(u8),
    PutBytes(u8, u64),
    DeleteBytes(u8),
    PutSubstore(u8, u64),
    DeleteSubstore(u8),
    PutNonVerif(u8, u64),
    DeleteNonVerif(u8),
}

#[derive(Clone, Debug)]
struct FuzzBlock {
    ops: Vec<FuzzOp>,
    pin_snapshot: bool,
    reopen_policy: Option<Option<u64>>,
}

fn apply_fuzz_op(delta: &mut StateDelta<Snapshot>, op: &FuzzOp) {
    match op {
        FuzzOp::PutUtf8(k, v) => {
            delta.put_raw(format!("k/{k:02}"), format!("u-{v}").into_bytes());
        }
        FuzzOp::DeleteUtf8(k) => {
            delta.delete(format!("k/{k:02}"));
        }
        FuzzOp::PutBytes(k, v) => {
            delta.put_raw_bytes(vec![0xfe, 0x00, *k], v.to_be_bytes().to_vec());
        }
        FuzzOp::DeleteBytes(k) => {
            delta.delete_bytes(vec![0xfe, 0x00, *k]);
        }
        FuzzOp::PutSubstore(k, v) => {
            delta.put_raw(format!("ibc/{k:02}"), format!("s-{v}").into_bytes());
        }
        FuzzOp::DeleteSubstore(k) => {
            delta.delete(format!("ibc/{k:02}"));
        }
        FuzzOp::PutNonVerif(k, v) => {
            delta.nonverifiable_put_raw(
                format!("nv/{k:02}").into_bytes(),
                format!("n-{v}").into_bytes(),
            );
        }
        FuzzOp::DeleteNonVerif(k) => {
            delta.nonverifiable_delete(format!("nv/{k:02}").into_bytes());
        }
    }
}

fn arb_fuzz_op() -> impl proptest::strategy::Strategy<Value = FuzzOp> {
    use proptest::prelude::*;
    prop_oneof![
        (0u8..12, any::<u64>()).prop_map(|(k, v)| FuzzOp::PutUtf8(k, v)),
        (0u8..12).prop_map(FuzzOp::DeleteUtf8),
        (0u8..6, any::<u64>()).prop_map(|(k, v)| FuzzOp::PutBytes(k, v)),
        (0u8..6).prop_map(FuzzOp::DeleteBytes),
        (0u8..6, any::<u64>()).prop_map(|(k, v)| FuzzOp::PutSubstore(k, v)),
        (0u8..6).prop_map(FuzzOp::DeleteSubstore),
        (0u8..8, any::<u64>()).prop_map(|(k, v)| FuzzOp::PutNonVerif(k, v)),
        (0u8..8).prop_map(FuzzOp::DeleteNonVerif),
    ]
}

fn arb_fuzz_block() -> impl proptest::strategy::Strategy<Value = FuzzBlock> {
    use proptest::prelude::*;
    (
        prop::collection::vec(arb_fuzz_op(), 0..=10),
        any::<bool>(),
        prop_oneof![
            8 => Just(None),
            1 => Just(Some(None)),
            1 => (0u64..=6).prop_map(|k| Some(Some(k))),
        ],
    )
        .prop_map(|(ops, pin_snapshot, reopen_policy)| FuzzBlock {
            ops,
            pin_snapshot,
            reopen_policy,
        })
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

    #[test]
    fn fuzz_online_pruning_differential_oracle(
        initial_keep in 0u64..=6,
        blocks in proptest::collection::vec(arb_fuzz_block(), 15..=35),
    ) {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build tokio runtime");
        rt.block_on(async move {
            let prefixes = vec!["ibc".to_string()];
            let archive_dir = tempfile::tempdir().expect("archive tempdir");
            let pruned_dir = tempfile::tempdir().expect("pruned tempdir");

            let archive = Storage::load_with_retention(
                archive_dir.path().to_owned(),
                prefixes.clone(),
                RetentionPolicy::Archive,
            )
            .await
            .expect("load archive");
            let mut pruned = Storage::load_with_retention(
                pruned_dir.path().to_owned(),
                prefixes.clone(),
                RetentionPolicy::KeepVersions(initial_keep),
            )
            .await
            .expect("load pruned");

            let mut pinned_snaps: Vec<(Snapshot, RootHash, Vec<(String, Option<Vec<u8>>)>)> =
                Vec::new();

            for (height, block) in blocks.iter().enumerate() {
                if let Some(new_policy_opt) = block.reopen_policy {
                    // Verify and drop pinned RocksDB snapshots before releasing the DB lock.
                    for (snap, expected_root, expected_vals) in pinned_snaps.drain(..) {
                        assert_eq!(
                            snap.root_hash().await.expect("pinned root hash"),
                            expected_root,
                            "pinned snapshot root hash corrupted at version {}",
                            snap.version()
                        );
                        for (k, expected_v) in expected_vals {
                            assert_eq!(
                                snap.get_raw(&k).await.expect("pinned read"),
                                expected_v,
                                "pinned snapshot value corrupted for {k} at version {}",
                                snap.version()
                            );
                        }
                    }
                    pruned.release().await;
                    let policy = match new_policy_opt {
                        Some(k) => RetentionPolicy::KeepVersions(k),
                        None => RetentionPolicy::Archive,
                    };
                    pruned = Storage::load_with_retention(
                        pruned_dir.path().to_owned(),
                        prefixes.clone(),
                        policy,
                    )
                    .await
                    .expect("reopen pruned");
                }

                let mut d_a = StateDelta::new(archive.latest_snapshot());
                let mut d_p = StateDelta::new(pruned.latest_snapshot());
                for op in &block.ops {
                    apply_fuzz_op(&mut d_a, op);
                    apply_fuzz_op(&mut d_p, op);
                }

                let r_a = archive.commit(d_a).await.expect("commit archive");
                let r_p = pruned.commit(d_p).await.expect("commit pruned");
                assert_eq!(r_p, r_a, "root hash divergence at height {height}");
                assert_eq!(pruned.latest_version(), archive.latest_version());

                let s_a = archive.latest_snapshot();
                let s_p = pruned.latest_snapshot();

                let mut snap_vals = Vec::new();
                for k in 0u8..12 {
                    let key = format!("k/{k:02}");
                    let va = s_a.get_raw(&key).await.expect("read archive utf8");
                    let vp = s_p.get_raw(&key).await.expect("read pruned utf8");
                    assert_eq!(vp, va, "utf8 mismatch for {key} at height {height}");
                    if block.pin_snapshot && k < 4 {
                        snap_vals.push((key, vp));
                    }
                }
                for k in 0u8..6 {
                    let key = vec![0xfe, 0x00, k];
                    let va = s_a.get_raw_bytes(&key).await.expect("read archive bytes");
                    let vp = s_p.get_raw_bytes(&key).await.expect("read pruned bytes");
                    assert_eq!(vp, va, "bytes mismatch for {k} at height {height}");
                }
                for k in 0u8..6 {
                    let key = format!("ibc/{k:02}");
                    let va = s_a.get_raw(&key).await.expect("read archive ibc");
                    let vp = s_p.get_raw(&key).await.expect("read pruned ibc");
                    assert_eq!(vp, va, "substore mismatch for {key} at height {height}");
                }
                for k in 0u8..8 {
                    let key = format!("nv/{k:02}");
                    let va = s_a
                        .nonverifiable_get_raw(key.as_bytes())
                        .await
                        .expect("read archive nv");
                    let vp = s_p
                        .nonverifiable_get_raw(key.as_bytes())
                        .await
                        .expect("read pruned nv");
                    assert_eq!(vp, va, "nonverifiable mismatch for {key} at height {height}");
                }

                if block.pin_snapshot {
                    pinned_snaps.push((s_p, r_p, snap_vals));
                }
            }

            // Every pinned historical snapshot must retain its exact root hash and values.
            for (snap, expected_root, expected_vals) in pinned_snaps {
                assert_eq!(
                    snap.root_hash().await.expect("pinned root hash"),
                    expected_root,
                    "pinned snapshot root hash corrupted at version {}",
                    snap.version()
                );
                for (k, expected_v) in expected_vals {
                    assert_eq!(
                        snap.get_raw(&k).await.expect("pinned read"),
                        expected_v,
                        "pinned snapshot value corrupted for {k} at version {}",
                        snap.version()
                    );
                }
            }

            // Proof generation check (existence or non-existence) on non-empty final state.
            let final_s = pruned.latest_snapshot();
            if final_s.root_hash().await.expect("final root") != RootHash([0u8; 32]) {
                let (_v, proof_0) = final_s
                    .get_with_proof(b"k/00".to_vec())
                    .await
                    .expect("proof k/00");
                assert!(!proof_0.proofs.is_empty());
                let (absent, proof_absent) = final_s
                    .get_with_proof(b"never/written".to_vec())
                    .await
                    .expect("proof absent");
                assert!(absent.is_none());
                assert!(!proof_absent.proofs.is_empty());
            }
            drop(final_s);

            // Drop all snapshots before release() to avoid lingering Arcs.
            pruned.release().await;
            archive.release().await;
        });
    }
}

#[cfg(feature = "migration")]
#[tokio::test]
async fn online_pruning_commit_in_place_after_delete() -> anyhow::Result<()> {
    let archive = TempStorage::new_with_retention(RetentionPolicy::Archive).await?;
    let pruned = TempStorage::new_with_retention(RetentionPolicy::KeepVersions(2)).await?;

    for step in 0u64..5 {
        let mut d_a = StateDelta::new(archive.latest_snapshot());
        let mut d_p = StateDelta::new(pruned.latest_snapshot());
        d_a.put_raw("anchor".to_string(), b"keep-tree-nonempty".to_vec());
        d_p.put_raw("anchor".to_string(), b"keep-tree-nonempty".to_vec());
        d_a.put_raw("mig/k".to_string(), format!("init-{step}").into_bytes());
        d_p.put_raw("mig/k".to_string(), format!("init-{step}").into_bytes());
        assert_eq!(archive.commit(d_a).await?, pruned.commit(d_p).await?);
    }

    // Delete "mig/k" at version 5 (records STALE_TAG_VALUE_DELETED at v=5 in pruned).
    {
        let mut d_a = StateDelta::new(archive.latest_snapshot());
        let mut d_p = StateDelta::new(pruned.latest_snapshot());
        d_a.delete("mig/k".to_string());
        d_p.delete("mig/k".to_string());
        assert_eq!(archive.commit(d_a).await?, pruned.commit(d_p).await?);
        assert_eq!(pruned.latest_version(), 5);
    }

    // Resurrect "mig/k" at version 5 via in-place migration commit.
    {
        let mut d_a = StateDelta::new(archive.latest_snapshot());
        let mut d_p = StateDelta::new(pruned.latest_snapshot());
        d_a.put_raw("mig/k".to_string(), b"resurrected".to_vec());
        d_p.put_raw("mig/k".to_string(), b"resurrected".to_vec());
        let r_a = archive.commit_in_place(d_a).await?;
        let r_p = pruned.commit_in_place(d_p).await?;
        assert_eq!(r_p, r_a);
    }

    // Advance well past cutoff >= 5; the invalidated stale delete marker must NOT wipe "mig/k".
    for step in 6u64..16 {
        let mut d_a = StateDelta::new(archive.latest_snapshot());
        let mut d_p = StateDelta::new(pruned.latest_snapshot());
        d_a.put_raw("other".to_string(), format!("{step}").into_bytes());
        d_p.put_raw("other".to_string(), format!("{step}").into_bytes());
        let r_a = archive.commit(d_a).await?;
        let r_p = pruned.commit(d_p).await?;
        assert_eq!(r_p, r_a, "root hash mismatch at step {step}");
        assert_eq!(
            pruned.latest_snapshot().get_raw("mig/k").await?,
            Some(b"resurrected".to_vec()),
            "resurrected key wiped at step {step}"
        );
    }

    Ok(())
}

#[tokio::test]
async fn online_pruning_interop_with_offline_prune_and_substores() -> anyhow::Result<()> {
    let prefixes = vec!["ibc-data".to_string()];
    let src_dir = tempfile::tempdir()?;
    let dst_dir = tempfile::tempdir()?;

    let (expected_version, expected_root) = {
        let s = Storage::load_with_retention(
            src_dir.path().to_owned(),
            prefixes.clone(),
            RetentionPolicy::KeepVersions(4),
        )
        .await?;
        for step in 0u64..40 {
            let mut d = StateDelta::new(s.latest_snapshot());
            d.put_raw(format!("m/{}", step % 5), format!("m-{step}").into_bytes());
            if step % 3 == 0 {
                d.put_raw("ibc-data/c/0".to_string(), format!("i-{step}").into_bytes());
            }
            s.commit(d).await?;
        }
        let v = s.latest_version();
        let r = s.latest_snapshot().root_hash().await?;
        s.release().await;
        (v, r)
    };

    let cf_names = DB::list_cf(&Options::default(), src_dir.path())?;
    assert!(cf_names.iter().any(|c| c == "substore--jmt-stale"));
    assert!(cf_names.iter().any(|c| c == "substore-ibc-data-jmt-stale"));

    // Mirror pd migrate prune: skip rebuilt JMT CFs plus every *-jmt-stale CF.
    let mut rebuilt = vec![
        "substore--jmt".to_string(),
        "substore--jmt-values".to_string(),
    ];
    for cf_name in &cf_names {
        if cf_name.ends_with("-jmt-stale") && !rebuilt.iter().any(|r| r == cf_name) {
            rebuilt.push(cf_name.clone());
        }
    }

    let old_storage = Storage::load(src_dir.path().to_owned(), prefixes.clone()).await?;
    let old_snap = old_storage.latest_snapshot();
    let new_storage = Storage::load(dst_dir.path().to_owned(), prefixes.clone()).await?;
    let cfg = PruneConfig::default();
    let report = prune_main_substore(&old_storage, old_snap, &new_storage, expected_version, &cfg)?;
    assert_eq!(report.root, expected_root);
    copy_column_families(&old_storage.db(), &new_storage.db(), &cf_names, &rebuilt)?;
    verify_column_families(&old_storage.db(), &new_storage.db(), &cf_names, &rebuilt)?;
    new_storage.release().await;
    old_storage.release().await;

    let reopened = Storage::load(dst_dir.path().to_owned(), prefixes).await?;
    assert_eq!(reopened.latest_version(), expected_version);
    assert_eq!(reopened.latest_snapshot().root_hash().await?, expected_root);
    assert_eq!(
        reopened.latest_snapshot().get_raw("ibc-data/c/0").await?,
        Some(b"i-39".to_vec())
    );
    reopened.release().await;

    Ok(())
}

#[tokio::test]
async fn tuned_rocksdb_opens_legacy_default_db() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    // Create a minimal DB using bare Options::default() (simulating a pre-tuning node DB).
    {
        let mut opts = Options::default();
        opts.create_if_missing(true);
        opts.create_missing_column_families(true);
        let cfs = vec![
            "config",
            "substore--jmt",
            "substore--jmt-keys",
            "substore--jmt-values",
            "substore--jmt-keys-by-keyhash",
            "substore--nonverifiable",
        ];
        let db = DB::open_cf(&opts, dir.path(), cfs)?;
        let cf_cfg = db.cf_handle("config").expect("config cf");
        db.put_cf(cf_cfg, b"ibc-data", b"")?;
        drop(db);
    }

    // Reopen through Storage with tuned descriptors, commit 20 blocks, verify reopen.
    let expected_root = {
        let s = Storage::load_with_retention(
            dir.path().to_owned(),
            vec!["ibc-data".to_string()],
            RetentionPolicy::KeepVersions(5),
        )
        .await?;
        let mut root = RootHash([0u8; 32]);
        for step in 0u64..20 {
            let mut d = StateDelta::new(s.latest_snapshot());
            d.put_raw(format!("leg/{}", step % 4), format!("v-{step}").into_bytes());
            root = s.commit(d).await?;
        }
        s.release().await;
        root
    };

    let s = Storage::load_with_retention(
        dir.path().to_owned(),
        vec!["ibc-data".to_string()],
        RetentionPolicy::Archive,
    )
    .await?;
    assert_eq!(s.latest_version(), 19);
    assert_eq!(s.latest_snapshot().root_hash().await?, expected_root);
    assert_eq!(
        s.latest_snapshot().get_raw("leg/3").await?,
        Some(b"v-19".to_vec())
    );
    s.release().await;

    Ok(())
}

#[tokio::test]
async fn node_cache_serves_top_levels_and_bounds_memory() -> anyhow::Result<()> {
    let storage = TempStorage::new_with_retention(RetentionPolicy::KeepVersions(5)).await?;
    for step in 0u64..30 {
        let mut d = StateDelta::new(storage.latest_snapshot());
        for i in 0..8 {
            d.put_raw(format!("nc/{i}"), format!("v-{step}-{i}").into_bytes());
        }
        storage.commit(d).await?;
    }

    let snap = storage.latest_snapshot();
    for i in 0..8 {
        assert_eq!(
            snap.get_raw(&format!("nc/{i}")).await?,
            Some(format!("v-29-{i}").into_bytes())
        );
    }
    let _ = snap.root_hash().await?;
    assert!(
        storage.node_cache().hits() > 0,
        "expected top-of-tree JMT node cache hits > 0"
    );
    assert!(
        storage.node_cache().len() <= crate::store::node_cache::DEFAULT_MAX_CACHED_NODES,
        "node cache exceeded bound"
    );

    #[cfg(feature = "migration")]
    {
        let mut d = StateDelta::new(storage.latest_snapshot());
        d.put_raw("nc/0".to_string(), b"migrated".to_vec());
        storage.commit_in_place(d).await?;
        assert_eq!(
            storage.node_cache().len(),
            0,
            "commit_in_place must clear top-of-tree node cache"
        );
        assert_eq!(
            storage.latest_snapshot().get_raw("nc/0").await?,
            Some(b"migrated".to_vec())
        );
    }

    Ok(())
}

#[tokio::test]
async fn latest_only_layout_mismatch_fails_closed() -> anyhow::Result<()> {
    // 1. Fresh LatestOnly DB cannot be opened in Archive or KeepVersions mode.
    let lo_dir = tempfile::tempdir()?;
    {
        let s = Storage::load_with_retention(
            lo_dir.path().to_owned(),
            vec![],
            RetentionPolicy::LatestOnly,
        )
        .await?;
        let mut d = StateDelta::new(s.latest_snapshot());
        d.put_raw("a".to_string(), b"1".to_vec());
        s.commit(d).await?;
        s.release().await;
    }
    assert!(Storage::load(lo_dir.path().to_owned(), vec![]).await.is_err());
    assert!(Storage::load_with_retention(
        lo_dir.path().to_owned(),
        vec![],
        RetentionPolicy::KeepVersions(5),
    )
    .await
    .is_err());

    // 2. Populated versioned DB cannot be opened in LatestOnly mode.
    let ver_dir = tempfile::tempdir()?;
    {
        let s = Storage::load(ver_dir.path().to_owned(), vec![]).await?;
        let mut d = StateDelta::new(s.latest_snapshot());
        d.put_raw("a".to_string(), b"1".to_vec());
        s.commit(d).await?;
        s.release().await;
    }
    assert!(Storage::load_with_retention(
        ver_dir.path().to_owned(),
        vec![],
        RetentionPolicy::LatestOnly,
    )
    .await
    .is_err());

    Ok(())
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

    #[test]
    fn latest_only_in_place_differential_fuzzer(
        blocks in proptest::collection::vec(
            (
                proptest::collection::vec(arb_fuzz_op(), 0..=10),
                proptest::prelude::any::<bool>(),
                proptest::prelude::prop_oneof![
                    5 => proptest::prelude::Just(false),
                    1 => proptest::prelude::Just(true),
                ],
            ),
            12..=28,
        )
    ) {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build tokio runtime");
        rt.block_on(async move {
            let prefixes = vec!["ibc".to_string()];
            let archive_dir = tempfile::tempdir().expect("archive tempdir");
            let lo_dir = tempfile::tempdir().expect("latest-only tempdir");

            let archive = Storage::load_with_retention(
                archive_dir.path().to_owned(),
                prefixes.clone(),
                RetentionPolicy::Archive,
            )
            .await
            .expect("load archive");
            let mut latest_only = Storage::load_with_retention(
                lo_dir.path().to_owned(),
                prefixes.clone(),
                RetentionPolicy::LatestOnly,
            )
            .await
            .expect("load latest-only");

            let mut pinned_snaps: Vec<(Snapshot, RootHash, Vec<(String, Option<Vec<u8>>)>)> =
                Vec::new();

            for (height, (ops, pin_snapshot, do_reopen)) in blocks.iter().enumerate() {
                if *do_reopen {
                    for (snap, expected_root, expected_vals) in pinned_snaps.drain(..) {
                        assert_eq!(
                            snap.root_hash().await.expect("pinned root hash"),
                            expected_root
                        );
                        for (k, expected_v) in expected_vals {
                            assert_eq!(snap.get_raw(&k).await.expect("pinned read"), expected_v);
                        }
                    }
                    latest_only.release().await;
                    latest_only = Storage::load_with_retention(
                        lo_dir.path().to_owned(),
                        prefixes.clone(),
                        RetentionPolicy::LatestOnly,
                    )
                    .await
                    .expect("reopen latest-only");
                }

                let mut d_a = StateDelta::new(archive.latest_snapshot());
                let mut d_l = StateDelta::new(latest_only.latest_snapshot());
                for op in ops {
                    apply_fuzz_op(&mut d_a, op);
                    apply_fuzz_op(&mut d_l, op);
                }

                let r_a = archive.commit(d_a).await.expect("commit archive");
                let r_l = latest_only.commit(d_l).await.expect("commit latest-only");
                assert_eq!(r_l, r_a, "LatestOnly root mismatch at height {height}");
                assert_eq!(latest_only.latest_version(), archive.latest_version());

                let s_a = archive.latest_snapshot();
                let s_l = latest_only.latest_snapshot();
                let mut snap_vals = Vec::new();
                for k in 0u8..12 {
                    let key = format!("k/{k:02}");
                    let va = s_a.get_raw(&key).await.expect("archive utf8");
                    let vl = s_l.get_raw(&key).await.expect("latest-only utf8");
                    assert_eq!(vl, va, "utf8 mismatch for {key} at height {height}");
                    if *pin_snapshot && k < 4 {
                        snap_vals.push((key, vl));
                    }
                }
                for k in 0u8..6 {
                    let key = vec![0xfe, 0x00, k];
                    assert_eq!(
                        s_l.get_raw_bytes(&key).await.expect("lo bytes"),
                        s_a.get_raw_bytes(&key).await.expect("ar bytes")
                    );
                }
                for k in 0u8..6 {
                    let key = format!("ibc/{k:02}");
                    assert_eq!(
                        s_l.get_raw(&key).await.expect("lo ibc"),
                        s_a.get_raw(&key).await.expect("ar ibc")
                    );
                }
                for k in 0u8..8 {
                    let key = format!("nv/{k:02}");
                    assert_eq!(
                        s_l.nonverifiable_get_raw(key.as_bytes()).await.expect("lo nv"),
                        s_a.nonverifiable_get_raw(key.as_bytes()).await.expect("ar nv")
                    );
                }
                if *pin_snapshot {
                    pinned_snaps.push((s_l, r_l, snap_vals));
                }
            }

            // Verify pinned snapshots survived in-place overwrites via RocksDB MVCC.
            for (snap, expected_root, expected_vals) in pinned_snaps.drain(..) {
                assert_eq!(snap.root_hash().await.expect("pinned root"), expected_root);
                for (k, expected_v) in expected_vals {
                    assert_eq!(snap.get_raw(&k).await.expect("pinned read"), expected_v);
                }
            }

            // Verify ZERO *-jmt-stale CFs and strictly O(live) key counts.
            let lo_db = latest_only.db();
            let live_keys = count_cf_entries(&lo_db, "substore--jmt-keys");
            let lo_vals = count_cf_entries(&lo_db, "substore--jmt-values");
            let lo_nodes = count_cf_entries(&lo_db, "substore--jmt");
            assert_eq!(
                lo_vals, live_keys,
                "LatestOnly jmt-values ({lo_vals}) must equal live keys ({live_keys})"
            );
            assert!(
                lo_nodes <= live_keys * 2 + 16,
                "LatestOnly jmt nodes ({lo_nodes}) exceeded O(live={live_keys}) bound"
            );
            drop(lo_db);

            let final_s = latest_only.latest_snapshot();
            if final_s.root_hash().await.expect("final root") != RootHash([0u8; 32]) {
                let (_v, proof) = final_s
                    .get_with_proof(b"k/00".to_vec())
                    .await
                    .expect("lo proof");
                assert!(!proof.proofs.is_empty());
            }
            drop(final_s);

            latest_only.release().await;
            archive.release().await;

            let cfs = DB::list_cf(&Options::default(), lo_dir.path()).expect("list cfs");
            assert!(
                !cfs.iter().any(|c| c.ends_with("-jmt-stale")),
                "LatestOnly must not create *-jmt-stale CFs: {cfs:?}"
            );
        });
    }
}
