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
