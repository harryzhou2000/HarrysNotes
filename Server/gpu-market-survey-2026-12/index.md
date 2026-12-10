---
title: "GPU 选型与八卡服务器报价对照"
description: "38 款 RTX 显卡的交互选型器，以及供应商 A、B、C的配置与报价。"
date: 2026-12-10T19:30:00+08:00
slug: gpu-market-survey-2026-12
type: post
draft: false
comments: false
build:
  publishResources: false
tags: ["GPU", "服务器"]
---

这里汇总两次调研。12 月 9 日的 GPU 市场快照用于比较单卡和同型号多卡方案。12 月 10 日收到的三家供应商报价用于比较具体服务器配置与采购金额。金额均为人民币。

## 交互式 GPU 选型器

选型器保留市场快照中的 **38 款 RTX 型号及原始估价**，覆盖 Ampere、Ada 和 Blackwell。部分估价沿用 11 月的行情参考。切换到「型号与估价」可搜索型号、看估价日期与来源，也可以在当前浏览器中试填单价、带宽和板卡功耗，选择「恢复原始数据」即可还原。

默认按 **50 万元预算、最多 4 卡、总显存带宽降序**展示。演示 8 卡采购时，可以把卡数设为 8，勾选「必须配足卡数」并选择「单卡显存至少 48 GB」。若将裸机计入整机预算，可在「非 GPU 开支预留」填入相应金额。图表随排序更新，配置表和市场数据均可导出 CSV。

{{< gpu-planner >}}

例如，默认预算下，**4 × RTX 5090 D** 的 GPU 估算合计为 **¥139,596**，总显存 **128 GB**，标称带宽之和 **7.168 TB/s**。**4 × RTX PRO 6000D 84GB** 的 GPU 估算合计为 **¥254,000**，总显存 **336 GB**，标称带宽之和 **5.592 TB/s**。显存总量是各卡容量之和，单个任务能使用多少取决于切分方式。带宽之和按各卡标称规格计算，实际吞吐还取决于工作负载、PCIe 拓扑和卡间通信。

## 三家服务器报价

以下对照使用 **2026 年 12 月 10 日**的三张报价单及补充报来的单卡价格。**裸机**指随报价所列配置交付的服务器，去掉 GPU 后其余部件仍计入。

<style>
.gpu-quote-compare table { min-width: 42rem; }
.gpu-quote-compare th:first-child { width: 22%; }
.gpu-quote-compare th { background: var(--tr-even-background-color); }
</style>

### 主机配置

<div class="gpu-quote-compare">

| 项目 | 供应商 A | 供应商 B | 供应商 C |
| --- | --- | --- | --- |
| 机型与 GPU 插槽 | 4U 原装机架，报价单写「AMD EPYC 7002/7003 8GPU 平台」¹ | 4U，8 个 PCIe 5.0 ×16 GPU 槽，支持双宽全高卡直通 | 直通平台，双路第四／第五代至强，32 个内存槽，支持 8 卡 |
| CPU | 2 × AMD EPYC 9554，合计 128 核／256 线程 | 2 × Intel Xeon Gold 6530，合计 64 核／128 线程 | 2 × Intel Xeon Platinum 8457C，合计 96 核／192 线程 |
| 内存 | 4 × 64 GB，合计 **256 GB** DDR5-4800 RECC | 8 × 64 GB，合计 **512 GB** DDR5-5600 ECC RDIMM | 8 × 32 GB，合计 **256 GB** DDR5-5600 RECC |
| 存储 | 2 TB NVMe M.2 + 8 TB 企业级 HDD | 2 × 960 GB 企业级 SATA SSD（RAID 1）+ 4 × 20 TB 企业级 SATA HDD（RAID 5），LSI 9361-8i | 1.92 TB U.2 NVMe 企业级 SSD |
| 网络 | 未列 | 万兆网卡 | 双口千兆电口 |
| 电源 | 4 × 2700 W | 2700 W，2+2 冗余 | 4 × 2700 W 冗余模块 |
| 报价单内 GPU | 8 × RTX 4090 48GB | 8 × RTX 4090 48GB PCIe 涡轮 | 空栏，按无卡报价记录 |
| 质保及交付 | 整机 3 年，终身技术支持。5–7 个工作日交货 | 3 年。交期未列 | 整机 3 年，90 天内免费换新。款到发货，合同签订或付款后 5 个工作日内发货 |
| 报价有效期 | 7 天 | 15 天 | 1 天 |

</div>

¹ 供应商 A报价中的 CPU 与平台描述冲突。EPYC 9554 使用 **SP5／DDR5**，EPYC 7002／7003 属于 **SP3／DDR4** 平台。这里保留报价单原文，实际配置以确认后的主板型号为准。[AMD EPYC 9554 规格](https://www.amd.com/en/products/processors/server/epyc/4th-generation-9004-and-8004-series/amd-epyc-9554.html) · [AMD EPYC 7003 规格示例](https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7203.html) · [AMD EPYC 7002／7003 插槽说明](https://www.amd.com/content/dam/amd/en/documents/epyc-technical-docs/white-papers/overview-amd-epyc7003-series-processors-microarchitecture.pdf#page=5)

### 裸机、单卡与八卡总价

<div class="gpu-quote-compare">

| 项目（人民币） | 供应商 A | 供应商 B | 供应商 C |
| --- | --- | --- | --- |
| **裸机（无 GPU）** | **¥100,000** 未税，按明细拆算² | 未单列 | **¥126,000**，含 13% 增值税发票 |
| RTX 4090 48GB · 单卡 | ¥30,800，未税 | 未单列 | ¥35,500，补充报价，税票口径未说明 |
| RTX 4090 48GB · 8 卡小计 | ¥246,400，未税 | 未单列 | ¥284,000，按单价乘 8 |
| **RTX 4090 48GB · 八卡整机** | **¥346,400** 未税；普票 ¥363,720（优惠后 **¥363,000**）；专票 ¥381,040（优惠后 **¥381,000**） | **¥509,200**，原单整机价，税票口径未说明 | **¥410,000**，裸机加 8 卡，GPU 税票口径未说明 |
| RTX PRO 5000 · 单卡 | ¥46,000，补充报价，显存版本和税票口径待确认 | 未提供 | ¥51,000（48 GB），补充报价，税票口径未说明 |
| RTX PRO 5000 · 8 卡小计 | ¥368,000，按单价乘 8 | 未提供 | ¥408,000，按单价乘 8 |
| **RTX PRO 5000 · 八卡整机** | **¥468,000**，裸机加 8 卡，GPU 税票口径未说明 | 未提供 | **¥534,000**，裸机加 8 卡，GPU 税票口径未说明 |

</div>

² 供应商 A裸机按整机明细扣除 GPU，¥346,400 − ¥246,400 = ¥100,000，与 CPU、主板、内存及硬盘分项相加一致。表中写「裸机加 8 卡」的金额是静态加总，正式含税整机价需另行确认。供应商 B的整机价涵盖更多内存、带 RAID 的数据盘和万兆网卡，且未分拆 GPU 价格，因此三列整机价只能按所列配置和税票口径阅读。

供应商所报的 **RTX 4090 48GB** 按扩容卡记录。NVIDIA 的标准 RTX 4090 为 24 GB。供应商 C补充报价已明确 **RTX PRO 5000 48 GB**，供应商 A只明确了型号简称和单价。[NVIDIA RTX 4090 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090.html) · [NVIDIA RTX PRO 5000 规格](https://www.nvidia.com/en-gb/products/workstations/professional-desktop-gpus/rtx-pro-5000/)
