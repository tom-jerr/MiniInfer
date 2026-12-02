#!/usr/bin/env python3
"""Proposed chunk/overlap design; sequence is schematic, not measured."""
from pathlib import Path
import sys

from gen_unified_placement_diagrams import SVG, box, RUST, RUST_BG, PY, PY_BG, SEAM, SEAM_BG, INK2


def architecture():
  c = SVG('chunked_architecture',1320,640)
  c.text(40,45,'目标架构：Rust 统一调度，GPU metadata executor 可替换',25,weight='600')
  c.text(40,78,'设计方案；PyTorch 保有 model / allocation / stream；CPU policy 不解引用 CUDA 指针',15,fill=INK2)
  box(c,40,115,530,182,'Rust / RequestRecord · Scheduler',[
    'phase / req_epoch / scheduled → enqueued → completed',
    'decode credit + chunk budget；middle chunk 不采样',
    'prefix cursor + Ready extent；批量 completion',
    '计划只携带 host 值与注册资源 ID'],RUST,RUST_BG)
  box(c,650,115,630,182,'StepMetadataExecutor / Python 或 Rust native',[
    'Rust 直接写 pinned SoA → 一次 command H2D',
    '常驻 ReqTable + delta → GPU expand / future gather',
    'typed StepView；必要 CPU CSR 直供 FlashInfer',
    'tensor strong refs + stream / device guard + event'],PY,PY_BG)
  c.route([(570,156),(650,156)],stroke=RUST)
  c.route([(650,260),(570,260)],stroke=PY)
  c.text(40,337,'→ immutable rows / page deltas / sample map / state action / ABI version',15,fill=RUST)
  c.text(40,365,'← batch completion / accepted token subset / copy ACK；epoch 校验后推进',15,fill=PY)
  box(c,40,420,530,144,'Rust / Radix · TierIndex · Physical LeaseBook',[
    '页 / state / device / pinned host：单一资源权威',
    'LoadPending 与 Ready 分开，copy 后才 ACK',
    'placement 与 HiCache 共享 lease；预算独立'],RUST,RUST_BG)
  box(c,650,420,630,144,'PyTorch / ModelRunner 与 GPU storage',[
    'weights + KV + active state + FutureTokenMap',
    'forward / graph / sampling；只采样 selected rows',
    'maintenance / H2D / D2H streams 执行事件依赖'],SEAM,SEAM_BG)
  c.route([(40,280),(20,280),(20,400),(300,400),(300,420)],stroke=RUST)
  c.route([(960,297),(960,420)],stroke=PY)
  c.route([(570,465),(650,465)],stroke=RUST)
  c.route([(650,533),(570,533)],stroke=SEAM)
  c.text(40,610,'减少的是 CPU 重建 / FFI / 全页表上传；模型 GPU 算力与带宽不会因换语言自动降低。',15,fill=INK2)
  return c


def sequence():
  c = SVG('chunked_sequence',1320,640)
  c.text(40,45,'Chunk + decode + overlap + HiCache：LoadPending 不挡 decode',25,weight='600')
  c.text(40,78,'设计时序，不按比例；A 为长 prefill，D 为已有 decode，B 正在从 host 恢复',15,fill=INK2)
  for y,label in [(145,'host driver'),(265,'forward stream'),(385,'H2D stream'),(505,'Rust completion')]:
    c.text(40,y+30,label,16,weight='600')
    c.line(235,y+75,1280,y+75,stroke='#dadce0')
  def bar(x,y,w,text,color,bg):
    c.rect(x,y,w,55,fill=bg,stroke=color,rx=7)
    c.text(x+12,y+32,text,14,fill=color)
  bar(330,145,200,'plan N+1：D + A 续块',RUST,RUST_BG)
  bar(680,145,270,'接收 N 完成 / D token',PY,PY_BG)
  bar(960,145,160,'B ACK / plan N+2',PY,PY_BG)
  bar(245,265,355,'N：D decode + A 中间 chunk',PY,PY_BG)
  bar(650,265,340,'N+1：D decode + A 续块',PY,PY_BG)
  bar(1140,265,135,'N+2：D + B',PY,PY_BG)
  bar(330,385,520,'B：host read + device write lease，H2D 在飞',SEAM,SEAM_BG)
  bar(840,505,145,'A 已完成范围',RUST,RUST_BG)
  bar(1000,505,100,'B Ready',RUST,RUST_BG)
  c.route([(530,172),(610,172),(610,292),(650,292)],stroke=RUST)
  c.route([(600,307),(625,307),(625,187),(680,187)],stroke=PY)
  c.route([(910,200),(910,225),(995,225),(995,480),(910,480),(910,505)],stroke=PY)
  c.route([(850,412),(1025,412),(1025,235),(965,235),(965,200)],stroke=SEAM)
  c.route([(1040,200),(1040,480),(1050,480),(1050,505)],stroke=PY)
  c.route([(1120,172),(1130,172),(1130,292),(1140,292)],stroke=PY)
  c.text(40,610,'A 中间 chunk：NONE；D/final prefill：TOKEN。N+1 的 GPU 续算依赖 N 流顺序，不依赖 CPU 回读。',15,fill=INK2)
  return c


if __name__ == '__main__':
  out = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'assets'/'chunked'
  out.mkdir(parents=True,exist_ok=True)
  for diagram in (architecture(),sequence()):
    diagram.write(str(out))
