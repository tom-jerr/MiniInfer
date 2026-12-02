"""L3 extent 存储：记录往返、连续命中语义、重启重建、撕裂尾与 crc 损坏（纯 CPU）。

这是「对外只留格式」那条边界的落点：目录必须能只读记录头重建，坏尾巴必须被截断而不是
被索引。测试里所有场景都是**故意写坏**的（截断 / 翻转字节），因为真实崩溃现场就是这样。
"""

import os

import pytest

from miniinfer.kvcache.tier_io import (
  KIND_KV_RUN,
  KIND_STATE_SNAP,
  QUANT_BF16,
  QUANT_INT8,
  FlashExtentStore,
  TierRecord,
  decode_record,
  encode_record,
)

MODEL_TAG = 0x5157454E33_35  # "QWEN35"


def _meta(key: int, nbytes: int, *, pages: int = 3, token_first: int = 0) -> TierRecord:
  return TierRecord(
    key=key,
    kind=KIND_KV_RUN,
    quant=QUANT_BF16,
    page_size=16,
    model_tag=MODEL_TAG,
    token_first=token_first,
    token_len=pages * 16,
    nbytes=nbytes,
    page_hashes=tuple(key * 1000 + index for index in range(pages)),
  )


def _store(tmp_path, **kwargs) -> FlashExtentStore:
  return FlashExtentStore(tmp_path / "l3", **kwargs)


def test_record_round_trip_is_byte_exact():
  payload = bytes(range(256)) * 4
  meta = _meta(key=7, nbytes=len(payload))
  blob = encode_record(meta, payload)
  decoded, got, consumed = decode_record(blob)
  assert decoded.key == 7 and decoded.page_hashes == meta.page_hashes
  assert decoded.nbytes == len(payload) and decoded.quant == QUANT_BF16
  assert got == payload and consumed == len(blob)


def test_payload_length_must_match_the_header():
  with pytest.raises(ValueError):
    encode_record(_meta(key=1, nbytes=16), b"too short")


def test_crc_corruption_is_detected():
  payload = b"\x01" * 64
  blob = bytearray(encode_record(_meta(key=2, nbytes=len(payload)), payload))
  blob[-1] ^= 0xFF  # 翻转 payload 最后一字节
  with pytest.raises(ValueError, match="crc mismatch"):
    decode_record(bytes(blob))


def test_append_read_and_reopen(tmp_path):
  payloads = {key: bytes([key]) * 128 for key in (11, 12, 13)}
  with _store(tmp_path) as store:
    refs = {key: store.append(_meta(key=key, nbytes=128), body) for key, body in payloads.items()}
    for key, body in payloads.items():
      meta, got = store.read(refs[key])
      assert meta.key == key and got == body
    assert store.contains(12) and not store.contains(99)
    assert store.remove(12) is True and store.contains(12) is False

  # 重开（不重建）：目录是空的，读不存在的 ref 会失败
  fresh = _store(tmp_path)
  assert fresh.index == {}

  # 重建后目录回来，且 payload 仍可读
  index = fresh.scan_rebuild()
  # 注意：`remove` 只摘目录，不动 append-only 的文件；重建会重新看到那条记录
  # （缓存语义下可接受：数据仍然有效，只是多留了一份）。
  assert set(index) == {11, 12, 13}, "重建应从文件里重新发现所有记录"
  meta, got = fresh.read(index[13])
  assert meta.key == 13 and got == payloads[13]
  assert fresh.stats.objects == 3 and fresh.stats.dropped_tail_bytes == 0


def test_batch_exists_stops_at_the_first_gap(tmp_path):
  """前缀命中不能跳过缺页：中间少一条，后面的一律不算可用。"""
  with _store(tmp_path) as store:
    for key in (100, 101, 103, 104):  # 102 故意缺失
      store.append(_meta(key=key, nbytes=32), b"\x00" * 32)
    assert store.batch_exists([100, 101]) == 2
    assert store.batch_exists([100, 101, 102, 103, 104]) == 2
    assert store.batch_exists([102]) == 0
    assert store.batch_exists([]) == 0


def test_torn_tail_is_truncated_and_later_appends_are_clean(tmp_path):
  with _store(tmp_path) as store:
    store.append(_meta(key=1, nbytes=64), b"a" * 64)
    ref2 = store.append(_meta(key=2, nbytes=64), b"b" * 64)
    path = tmp_path / "l3" / ref2.segment

  # 模拟崩溃：最后一条记录只写了一半
  good = os.path.getsize(path)
  with path.open("r+b") as handle:
    handle.truncate(good - 40)

  fresh = _store(tmp_path)
  index = fresh.scan_rebuild()
  assert set(index) == {1}, "撕裂的那条不得进目录"
  # 扫描丢掉的是「最后一条好记录之后的所有字节」：第 2 条的头+哈希+crc+残留 payload
  first_total = len(encode_record(_meta(key=1, nbytes=64), b"a" * 64))
  assert fresh.stats.dropped_tail_bytes == good - 40 - first_total
  assert os.path.getsize(path) == first_total  # 已截断到最后一条好记录的末尾

  # 截断之后再追加：位置干净，重建能看到全部
  fresh.append(_meta(key=3, nbytes=32), b"c" * 32)
  again = _store(tmp_path)
  assert set(again.scan_rebuild()) == {1, 3}
  assert again.stats.dropped_tail_bytes == 0


def test_bad_crc_record_stops_the_scan(tmp_path):
  with _store(tmp_path) as store:
    store.append(_meta(key=5, nbytes=32), b"e" * 32)
    ref = store.append(_meta(key=6, nbytes=32), b"f" * 32)
    path = tmp_path / "l3" / ref.segment

  size = os.path.getsize(path)
  with path.open("r+b") as handle:
    handle.seek(size - 1)
    last = handle.read(1)
    handle.seek(size - 1)
    handle.write(bytes([last[0] ^ 0x5A]))

  fresh = _store(tmp_path)
  index = fresh.scan_rebuild()
  assert set(index) == {5}
  assert fresh.stats.crc_errors == 1
  assert fresh.stats.dropped_tail_bytes > 0


def test_overwrite_keeps_the_newest_pointer(tmp_path):
  with _store(tmp_path) as store:
    first = store.append(_meta(key=9, nbytes=16), b"old" + b"!" * 13)
    second = store.append(_meta(key=9, nbytes=16), b"new" + b"?" * 13)
    assert first.offset != second.offset
    assert store.stats.overwrites == 1 and store.stats.objects == 1
    meta, got = store.read(store.index[9])
    assert got.startswith(b"new")

  rebuilt = _store(tmp_path)
  assert set(rebuilt.scan_rebuild()) == {9}
  _, got = rebuilt.read(rebuilt.index[9])
  assert got.startswith(b"new"), "重建必须指向最后一条（append-only）"


def test_segment_rotation_keeps_every_record(tmp_path):
  with _store(tmp_path, segment_bytes=256) as store:
    for key in range(6):
      store.append(_meta(key=key, nbytes=48), bytes([key]) * 48)
  segments = sorted(p.name for p in (tmp_path / "l3").glob("segment_*.bin"))
  assert len(segments) >= 2, f"没触发分段轮转: {segments}"

  rebuilt = _store(tmp_path)
  index = rebuilt.scan_rebuild()
  assert set(index) == set(range(6))
  assert {index[key].segment for key in index} == set(segments), "记录应分散在多个 segment"
  for key in range(6):
    meta, payload = rebuilt.read(index[key])
    assert meta.key == key and payload == bytes([key]) * 48


def test_state_snapshot_kind_and_quant_survive_the_round_trip(tmp_path):
  payload = b"\x07" * 96
  meta = TierRecord(
    key=0xDEADBEEF,
    kind=KIND_STATE_SNAP,
    quant=QUANT_INT8,
    page_size=1,
    model_tag=MODEL_TAG,
    token_first=1024,
    token_len=0,
    nbytes=len(payload),
    page_hashes=(),
  )
  with _store(tmp_path) as store:
    ref = store.append(meta, payload)
    back, got = store.read(ref)
  assert back.kind == KIND_STATE_SNAP and back.quant == QUANT_INT8
  assert back.token_first == 1024 and back.page_hashes == () and got == payload


def test_empty_store_rebuild_is_a_no_op(tmp_path):
  store = _store(tmp_path)
  assert store.scan_rebuild() == {}
  assert store.total_bytes() == 0
  assert store.batch_exists([1, 2]) == 0
