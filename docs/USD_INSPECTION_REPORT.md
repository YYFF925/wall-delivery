# USD / USDC 资产全面体检报告

> 由 `scripts/inspect_usd.py` 使用 OpenUSD (`pxr`) 自动生成；完整结构化数据见 `docs/usd_inspection.json`。

## 1. 总览对比

| 资产 | upAxis | metersPerUnit | 世界尺寸 (m) | Prim数 | Mesh数 | 总顶点 | 总面数 | 含UV Mesh | Physics关节 | 贴图引用 (缺失) |
| --- | :---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `assets/robots/P320_Max/P320_Max.usd` | `Z` | `1.0` | 1.56×0.76×1.78 | 753 | 705 | 126,241 | 117,650 | 0/705 | 0 | 0 (0) |
| `assets/scenes/factory_office/Factory.usd` | `Z` | `1.0` | 8.40×16.40×7.20 | 40 | 8 | 1,038 | 1,051 | 8/8 | 0 | 6 (0) |
| `assets/scenes/factory_office/Office.usd` | `Z` | `1.0` | 4.40×8.40×3.50 | 36 | 8 | 264 | 314 | 8/8 | 0 | 5 (0) |
| `assets/scenes/interior_baked/无标题.usdc` | `Z` | `1.0` | 104.66×44.60×5.97 | 96 | 12 | 79,302 | 31,854 | 8/12 | 0 | 9 (0) |

## 2. `assets/robots/P320_Max/P320_Max.usd`

- **文件大小**：9,522,877 bytes
- **upAxis / metersPerUnit**：`Z` / `1.0`
- **defaultPrim**：`/P320_Max`
- **时间码**：1.0 – 192.0（fps=24.0, tcps=24.0）
- **世界包围盒（原始单位）**：min=[-1.135077, -0.3841, -0.0], max=[0.425, 0.38, 1.78], size=[1.560077, 0.7641, 1.78]
- **世界包围盒（米）**：min=[-1.1351, -0.3841, -0.0], max=[0.425, 0.38, 1.78], size=[1.5601, 0.7641, 1.78]
- **Prim 类型统计**：`{"Mesh": 705, "Xform": 17, "Material": 15, "Shader": 15, "Scope": 1}`
- **已应用 API Schema**：`{"MaterialBindingAPI": 705, "NodeDefAPI": 15}`

### 2.1.1 Physics 关节详情（共 0 个）
无标准 `UsdPhysics.Joint` 节点。

### 2.1.2 名称含运动/部件关键字的节点（共 16 个）
```text
/P320_Max/Joint_00 (Xform)
/P320_Max/Joint_00/Joint_01 (Xform)
/P320_Max/Joint_00/Joint_01/Joint_02 (Xform)
/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03 (Xform)
/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04 (Xform)
/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05 (Xform)
/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06 (Xform)
/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07 (Xform)
/P320_Max/Joint_00/Joint_08 (Xform)
/P320_Max/Joint_00/Joint_08/Joint_09 (Xform)
/P320_Max/Joint_00/Joint_10 (Xform)
/P320_Max/Joint_00/Joint_10/Joint_11 (Xform)
/P320_Max/Joint_00/Joint_12 (Xform)
/P320_Max/Joint_00/Joint_12/Joint_13 (Xform)
/P320_Max/Joint_00/Joint_14 (Xform)
/P320_Max/Joint_00/Joint_14/Joint_15 (Xform)
```

### 2.1.3 Mesh 与 UV 统计（共 705 个，总计 126,241 顶点 / 117,650 面）

| Mesh 路径 | 顶点 | 面数 | UV Primvars | 绑定材质 |
| --- | ---: | ---: | --- | --- |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0347` | 400 | 362 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0348` | 400 | 362 | `无` | `/P320_Max/Looks/M04` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0349` | 400 | 362 | `无` | `/P320_Max/Looks/M05` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0350` | 192 | 186 | `无` | `/P320_Max/Looks/M00` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0351` | 400 | 362 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0352` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0353` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0354` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0355` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0356` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0357` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0358` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0359` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0360` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0361` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0362` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0363` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0364` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0365` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0366` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0367` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0368` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0369` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0370` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0371` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0372` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0373` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0374` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0375` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0376` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0377` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0378` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0379` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0380` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0381` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0382` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0383` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0384` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0385` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0386` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0387` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0388` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0389` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0390` | 160 | 146 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0391` | 12 | 8 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0392` | 152 | 150 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0393` | 400 | 362 | `无` | `/P320_Max/Looks/M01` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0394` | 400 | 362 | `无` | `/P320_Max/Looks/M04` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0395` | 400 | 362 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0396` | 400 | 362 | `无` | `/P320_Max/Looks/M04` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0421` | 400 | 362 | `无` | `/P320_Max/Looks/M04` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0422` | 304 | 298 | `无` | `/P320_Max/Looks/M04` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0423` | 360 | 326 | `无` | `/P320_Max/Looks/M02` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0424` | 360 | 326 | `无` | `/P320_Max/Looks/M11` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0425` | 200 | 196 | `无` | `/P320_Max/Looks/M11` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0426` | 200 | 196 | `无` | `/P320_Max/Looks/M11` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0427` | 400 | 362 | `无` | `/P320_Max/Looks/M11` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0428` | 400 | 362 | `无` | `/P320_Max/Looks/M04` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0429` | 152 | 150 | `无` | `/P320_Max/Looks/M11` |
| `/P320_Max/Joint_00/Joint_01/Joint_02/Joint_03/Joint_04/Joint_05/Joint_06/Joint_07/Part_0430` | 400 | 362 | `无` | `/P320_Max/Looks/M02` |

> 仅展示前 60 个，完整 705 个见 `docs/usd_inspection.json`。

### 2.1.4 贴图与外部资源引用（共 0 条，缺失 0 条）

无外部贴图/资源引用。

### 2.1.5 层级树预览（展示 200/687 行）
```text
- P320_Max (Xform)
  - Looks (Scope)
    - M00 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M01 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M02 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M03 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M04 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M05 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M06 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M07 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M08 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M09 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M10 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M11 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M12 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M13 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
    - M14 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
  - Joint_00 (Xform)
    - Joint_01 (Xform)
      - Joint_02 (Xform)
        - Joint_03 (Xform)
          - Joint_04 (Xform)
            - Joint_05 (Xform)
              - Joint_06 (Xform)
                - Joint_07 (Xform)
                  - ... (67 children)
                - Part_0346 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
              - Part_0316 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
              - Part_0317 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
              - Part_0318 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
              - Part_0319 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0320 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0321 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0322 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0323 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0324 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0325 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0326 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0327 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0328 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0329 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0330 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0331 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
              - Part_0332 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
              - Part_0333 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0334 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0335 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0336 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0337 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0338 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0339 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0340 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0341 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0342 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0343 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
              - Part_0344 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
              - Part_0345 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
              - Part_0420 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0282 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0283 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0284 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0285 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0286 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0287 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0288 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0289 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0290 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0291 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0292 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0293 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0294 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0295 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0296 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0297 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0298 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0299 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0300 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0301 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0302 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0303 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0304 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0305 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0306 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0307 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0308 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0309 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0310 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0311 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0312 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0313 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0314 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0315 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0397 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0398 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0399 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0400 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0401 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0402 (Mesh, verts=152, faces=150) [schemas: MaterialBindingAPI]
            - Part_0403 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0404 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0405 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0406 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0407 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0408 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0409 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
            - Part_0410 (Mesh, verts=152, faces=150) [schemas: MaterialBindingAPI]
            - Part_0411 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
            - Part_0412 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
            - Part_0419 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0248 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0249 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0250 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0251 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0252 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0253 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0254 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0255 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0256 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0257 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0258 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0259 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0260 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0261 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0262 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0263 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0264 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0265 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0266 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0267 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0268 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0269 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0270 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0271 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0272 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0273 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0274 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0275 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
          - Part_0276 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
          - Part_0277 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0278 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0279 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0280 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0281 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0413 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0414 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0415 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0416 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
          - Part_0418 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
        - Part_0228 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
        - Part_0229 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
        - Part_0230 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
        - Part_0231 (Mesh, verts=400, faces=362) [schemas: MaterialBindingAPI]
        - Part_0232 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
        - Part_0233 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
        - Part_0234 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
        - Part_0235 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
        - Part_0236 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
        - Part_0237 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
        - Part_0238 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
        - Part_0239 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
        - Part_0240 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
        - Part_0241 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
        - Part_0242 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
        - Part_0243 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
        - Part_0244 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
        - Part_0245 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
        - Part_0246 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
        - Part_0247 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
      - Part_0224 (Mesh, verts=152, faces=150) [schemas: MaterialBindingAPI]
      - Part_0225 (Mesh, verts=152, faces=150) [schemas: MaterialBindingAPI]
      - Part_0226 (Mesh, verts=114, faces=113) [schemas: MaterialBindingAPI]
      - Part_0227 (Mesh, verts=114, faces=113) [schemas: MaterialBindingAPI]
      - Part_0616 (Mesh, verts=152, faces=150) [schemas: MaterialBindingAPI]
      - Part_0617 (Mesh, verts=152, faces=150) [schemas: MaterialBindingAPI]
      - Part_0618 (Mesh, verts=152, faces=150) [schemas: MaterialBindingAPI]
      - Part_0619 (Mesh, verts=987, faces=902) [schemas: MaterialBindingAPI]
      - Part_0620 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
      - Part_0621 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
      - Part_0622 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
      - Part_0623 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
      - Part_0624 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
      - Part_0625 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
      - Part_0626 (Mesh, verts=160, faces=146) [schemas: MaterialBindingAPI]
      - Part_0627 (Mesh, verts=12, faces=8) [schemas: MaterialBindingAPI]
      - Part_0628 (Mesh, verts=152, faces=150) [schemas: MaterialBindingAPI]
```

## 2. `assets/scenes/factory_office/Factory.usd`

- **文件大小**：103,068 bytes
- **upAxis / metersPerUnit**：`Z` / `1.0`
- **defaultPrim**：`/Factory`
- **时间码**：0.0 – 0.0（fps=24.0, tcps=24.0）
- **世界包围盒（原始单位）**：min=[-4.199998, -8.2, -0.0], max=[4.199998, 8.200001, 7.2], size=[8.399997, 16.400002, 7.2]
- **世界包围盒（米）**：min=[-4.2, -8.2, -0.0], max=[4.2, 8.2, 7.2], size=[8.4, 16.4, 7.2]
- **Prim 类型统计**：`{"Shader": 18, "Mesh": 8, "Material": 6, "GeomSubset": 6, "Xform": 1, "Scope": 1}`
- **已应用 API Schema**：`{"NodeDefAPI": 18, "MaterialBindingAPI": 14}`

### 2.2.1 Physics 关节详情（共 0 个）
无标准 `UsdPhysics.Joint` 节点。

### 2.2.3 Mesh 与 UV 统计（共 8 个，总计 1,038 顶点 / 1,051 面）

| Mesh 路径 | 顶点 | 面数 | UV Primvars | 绑定材质 |
| --- | ---: | ---: | --- | --- |
| `/Factory/Part_0000` | 8 | 12 | `st` | `/Factory/Looks/M00` |
| `/Factory/Part_0001` | 18 | 15 | `st` | 无 |
| `/Factory/Part_0002` | 24 | 20 | `st` | `/Factory/Looks/M01` |
| `/Factory/Part_0003` | 24 | 20 | `st` | `/Factory/Looks/M01` |
| `/Factory/Part_0004` | 20 | 36 | `st` | `/Factory/Looks/M01` |
| `/Factory/Part_0005` | 8 | 12 | `st` | 无 |
| `/Factory/Part_0006` | 928 | 924 | `st` | 无 |
| `/Factory/Part_0007` | 8 | 12 | `st` | `/Factory/Looks/M01` |

### 2.2.4 贴图与外部资源引用（共 6 条，缺失 0 条）

| 节点 | 属性 | 原始路径 | 解析结果 | 存在 |
| --- | --- | --- | --- | :---: |
| `/Factory/Looks/M00/Texture` | `inputs:file` | `textures/Factory_00.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Factory_00.png` | ✅ |
| `/Factory/Looks/M01/Texture` | `inputs:file` | `textures/Factory_01.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Factory_01.png` | ✅ |
| `/Factory/Looks/M02/Texture` | `inputs:file` | `textures/Factory_02.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Factory_02.png` | ✅ |
| `/Factory/Looks/M03/Texture` | `inputs:file` | `textures/Factory_03.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Factory_03.png` | ✅ |
| `/Factory/Looks/M04/Texture` | `inputs:file` | `textures/Factory_04.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Factory_04.png` | ✅ |
| `/Factory/Looks/M05/Texture` | `inputs:file` | `textures/Factory_05.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Factory_05.png` | ✅ |

### 2.2.5 层级树预览（展示 40/40 行）
```text
- Factory (Xform)
  - Looks (Scope)
    - M00 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
    - M01 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
    - M02 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
    - M03 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
    - M04 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
    - M05 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
  - Part_0000 (Mesh, verts=8, faces=12) [schemas: MaterialBindingAPI]
  - Part_0001 (Mesh, verts=18, faces=15) [schemas: MaterialBindingAPI]
    - mat0 (GeomSubset) [schemas: MaterialBindingAPI]
    - mat1 (GeomSubset) [schemas: MaterialBindingAPI]
  - Part_0002 (Mesh, verts=24, faces=20) [schemas: MaterialBindingAPI]
  - Part_0003 (Mesh, verts=24, faces=20) [schemas: MaterialBindingAPI]
  - Part_0004 (Mesh, verts=20, faces=36) [schemas: MaterialBindingAPI]
  - Part_0005 (Mesh, verts=8, faces=12) [schemas: MaterialBindingAPI]
    - mat0 (GeomSubset) [schemas: MaterialBindingAPI]
    - mat1 (GeomSubset) [schemas: MaterialBindingAPI]
  - Part_0006 (Mesh, verts=928, faces=924) [schemas: MaterialBindingAPI]
    - mat0 (GeomSubset) [schemas: MaterialBindingAPI]
    - mat1 (GeomSubset) [schemas: MaterialBindingAPI]
  - Part_0007 (Mesh, verts=8, faces=12) [schemas: MaterialBindingAPI]
```

## 2. `assets/scenes/factory_office/Office.usd`

- **文件大小**：33,040 bytes
- **upAxis / metersPerUnit**：`Z` / `1.0`
- **defaultPrim**：`/Office`
- **时间码**：0.0 – 0.0（fps=24.0, tcps=24.0）
- **世界包围盒（原始单位）**：min=[-2.199999, -4.200001, 0.0], max=[2.199998, 4.200001, 3.5], size=[4.399997, 8.400002, 3.5]
- **世界包围盒（米）**：min=[-2.2, -4.2, 0.0], max=[2.2, 4.2, 3.5], size=[4.4, 8.4, 3.5]
- **Prim 类型统计**：`{"Shader": 15, "Mesh": 8, "GeomSubset": 6, "Material": 5, "Xform": 1, "Scope": 1}`
- **已应用 API Schema**：`{"NodeDefAPI": 15, "MaterialBindingAPI": 14}`

### 2.3.1 Physics 关节详情（共 0 个）
无标准 `UsdPhysics.Joint` 节点。

### 2.3.3 Mesh 与 UV 统计（共 8 个，总计 264 顶点 / 314 面）

| Mesh 路径 | 顶点 | 面数 | UV Primvars | 绑定材质 |
| --- | ---: | ---: | --- | --- |
| `/Office/Part_0000` | 20 | 36 | `st` | `/Office/Looks/M00` |
| `/Office/Part_0001` | 8 | 6 | `st` | `/Office/Looks/M00` |
| `/Office/Part_0002` | 32 | 68 | `st` | `/Office/Looks/M00` |
| `/Office/Part_0003` | 164 | 160 | `st` | 无 |
| `/Office/Part_0004` | 8 | 12 | `st` | `/Office/Looks/M03` |
| `/Office/Part_0005` | 8 | 6 | `st` | 无 |
| `/Office/Part_0006` | 16 | 14 | `st` | 无 |
| `/Office/Part_0007` | 8 | 12 | `st` | `/Office/Looks/M00` |

### 2.3.4 贴图与外部资源引用（共 5 条，缺失 0 条）

| 节点 | 属性 | 原始路径 | 解析结果 | 存在 |
| --- | --- | --- | --- | :---: |
| `/Office/Looks/M00/Texture` | `inputs:file` | `textures/Office_00.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Office_00.png` | ✅ |
| `/Office/Looks/M01/Texture` | `inputs:file` | `textures/Office_01.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Office_01.png` | ✅ |
| `/Office/Looks/M02/Texture` | `inputs:file` | `textures/Office_02.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Office_02.png` | ✅ |
| `/Office/Looks/M03/Texture` | `inputs:file` | `textures/Office_03.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Office_03.png` | ✅ |
| `/Office/Looks/M04/Texture` | `inputs:file` | `textures/Office_04.png` | `E:\项目\墙面交付\assets\scenes\factory_office\textures\Office_04.png` | ✅ |

### 2.3.5 层级树预览（展示 36/36 行）
```text
- Office (Xform)
  - Looks (Scope)
    - M00 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
    - M01 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
    - M02 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
    - M03 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
    - M04 (Material)
      - Surface (Shader) [schemas: NodeDefAPI]
      - Texture (Shader) [schemas: NodeDefAPI]
      - UV (Shader) [schemas: NodeDefAPI]
  - Part_0000 (Mesh, verts=20, faces=36) [schemas: MaterialBindingAPI]
  - Part_0001 (Mesh, verts=8, faces=6) [schemas: MaterialBindingAPI]
  - Part_0002 (Mesh, verts=32, faces=68) [schemas: MaterialBindingAPI]
  - Part_0003 (Mesh, verts=164, faces=160) [schemas: MaterialBindingAPI]
    - mat0 (GeomSubset) [schemas: MaterialBindingAPI]
    - mat1 (GeomSubset) [schemas: MaterialBindingAPI]
  - Part_0004 (Mesh, verts=8, faces=12) [schemas: MaterialBindingAPI]
  - Part_0005 (Mesh, verts=8, faces=6) [schemas: MaterialBindingAPI]
    - mat0 (GeomSubset) [schemas: MaterialBindingAPI]
    - mat1 (GeomSubset) [schemas: MaterialBindingAPI]
  - Part_0006 (Mesh, verts=16, faces=14) [schemas: MaterialBindingAPI]
    - mat0 (GeomSubset) [schemas: MaterialBindingAPI]
    - mat1 (GeomSubset) [schemas: MaterialBindingAPI]
  - Part_0007 (Mesh, verts=8, faces=12) [schemas: MaterialBindingAPI]
```

## 2. `assets/scenes/interior_baked/无标题.usdc`

- **文件大小**：2,369,121 bytes
- **upAxis / metersPerUnit**：`Z` / `1.0`
- **defaultPrim**：`None`
- **时间码**：0.0 – 0.0（fps=24.0, tcps=24.0）
- **世界包围盒（原始单位）**：min=[-40.951958, -14.495817, 4.699986], max=[63.709045, 30.104177, 10.666862], size=[104.661003, 44.599993, 5.966876]
- **世界包围盒（米）**：min=[-40.952, -14.4958, 4.7], max=[63.709, 30.1042, 10.6669], size=[104.661, 44.6, 5.9669]
- **Prim 类型统计**：`{"Shader": 31, "Xform": 24, "Material": 13, "Scope": 13, "Mesh": 12, "GeomSubset": 2, "Untyped": 1}`
- **已应用 API Schema**：`{"NodeDefAPI": 31}`

### 2.4.1 Physics 关节详情（共 0 个）
无标准 `UsdPhysics.Joint` 节点。

### 2.4.3 Mesh 与 UV 统计（共 12 个，总计 79,302 顶点 / 31,854 面）

| Mesh 路径 | 顶点 | 面数 | UV Primvars | 绑定材质 |
| --- | ---: | ---: | --- | --- |
| `/Node_15/hognbei003/hognbei003` | 3,274 | 1,425 | `UVMap` | `/_materials/CompleteMap___hognbei003` |
| `/Node_7/lhj/lhj` | 36,667 | 13,922 | `无` | `/_materials/lhj___Silver_mullions` |
| `/Node_9/hognbei000/hognbei000` | 2,324 | 941 | `UVMap` | `/_materials/CompleteMap___hognbei000` |
| `/Node_11/hognbei001/hognbei001` | 1,385 | 675 | `UVMap` | `/_materials/CompleteMap___hognbei001` |
| `/Node_13/hognbei002/hognbei002` | 3,199 | 1,399 | `UVMap` | `/_materials/CompleteMap___hognbei002` |
| `/Node_19/hognbei005/hognbei005` | 3,347 | 1,620 | `UVMap` | `/_materials/CompleteMap___hognbei005` |
| `/Node_21/hognbei006/hognbei006` | 3,413 | 1,428 | `UVMap` | `/_materials/CompleteMap___hognbei006` |
| `/Node_23/buhongbei01/buhongbei01` | 2,699 | 1,264 | `无` | `/_materials/buhongbei01___Porcelain_caps` |
| `/Node_17/hognbei004/hognbei004` | 2,349 | 1,200 | `UVMap` | `/_materials/CompleteMap___hognbei004` |
| `/Node_1/hbdimian/hbdimian` | 615 | 260 | `UVMap` | `/_materials/Stone___ground____satin_reflection` |
| `/Node_3/boli/boli` | 19,992 | 7,704 | `无` | `/_materials/boli___Smoked_glass` |
| `/Node_5/buhognbeilangan/buhognbeilangan` | 38 | 16 | `无` | `/_materials/buhognbeilangan___Graphite_rails` |

### 2.4.4 贴图与外部资源引用（共 9 条，缺失 0 条）

| 节点 | 属性 | 原始路径 | 解析结果 | 存在 |
| --- | --- | --- | --- | :---: |
| `/_materials/CompleteMap___hognbei003/preview/_____________001` | `inputs:file` | `./textures/hognbei003_CompleteMap.png` | `E:\项目\墙面交付\assets\scenes\interior_baked\textures\hognbei003_CompleteMap.png` | ✅ |
| `/_materials/CompleteMap___hognbei000/preview/_____________001` | `inputs:file` | `./textures/hognbei000_CompleteMap.png` | `E:\项目\墙面交付\assets\scenes\interior_baked\textures\hognbei000_CompleteMap.png` | ✅ |
| `/_materials/CompleteMap___hognbei001/preview/_____________001` | `inputs:file` | `./textures/hognbei001_CompleteMap.png` | `E:\项目\墙面交付\assets\scenes\interior_baked\textures\hognbei001_CompleteMap.png` | ✅ |
| `/_materials/CompleteMap___hognbei002/preview/_____________001` | `inputs:file` | `./textures/hognbei002_CompleteMap.png` | `E:\项目\墙面交付\assets\scenes\interior_baked\textures\hognbei002_CompleteMap.png` | ✅ |
| `/_materials/CompleteMap___hognbei005/preview/_____________001` | `inputs:file` | `./textures/hognbei005_CompleteMap.png` | `E:\项目\墙面交付\assets\scenes\interior_baked\textures\hognbei005_CompleteMap.png` | ✅ |
| `/_materials/CompleteMap___hognbei006/preview/_____________001` | `inputs:file` | `./textures/hognbei006_CompleteMap.png` | `E:\项目\墙面交付\assets\scenes\interior_baked\textures\hognbei006_CompleteMap.png` | ✅ |
| `/_materials/CompleteMap___hognbei004/preview/_____________001` | `inputs:file` | `./textures/hognbei004_CompleteMap.png` | `E:\项目\墙面交付\assets\scenes\interior_baked\textures\hognbei004_CompleteMap.png` | ✅ |
| `/_materials/Stone___ground____satin_reflection/preview/_____________001` | `inputs:file` | `./textures/hbdimian_CompleteMap.png` | `E:\项目\墙面交付\assets\scenes\interior_baked\textures\hbdimian_CompleteMap.png` | ✅ |
| `/_materials/CompleteMap___hbdimian_edge/preview/_____________001` | `inputs:file` | `./textures/hbdimian_CompleteMap.png` | `E:\项目\墙面交付\assets\scenes\interior_baked\textures\hbdimian_CompleteMap.png` | ✅ |

### 2.4.5 层级树预览（展示 96/96 行）
```text
- Node_15 (Xform)
  - hognbei003 (Xform)
    - hognbei003 (Mesh, verts=3274, faces=1425)
- _materials (Untyped)
  - CompleteMap___hognbei003 (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
      - _____________001 (Shader) [schemas: NodeDefAPI]
      - uvmap (Shader) [schemas: NodeDefAPI]
  - lhj___Silver_mullions (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
  - CompleteMap___hognbei000 (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
      - _____________001 (Shader) [schemas: NodeDefAPI]
      - uvmap (Shader) [schemas: NodeDefAPI]
  - CompleteMap___hognbei001 (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
      - _____________001 (Shader) [schemas: NodeDefAPI]
      - uvmap (Shader) [schemas: NodeDefAPI]
  - CompleteMap___hognbei002 (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
      - _____________001 (Shader) [schemas: NodeDefAPI]
      - uvmap (Shader) [schemas: NodeDefAPI]
  - CompleteMap___hognbei005 (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
      - _____________001 (Shader) [schemas: NodeDefAPI]
      - uvmap (Shader) [schemas: NodeDefAPI]
  - CompleteMap___hognbei006 (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
      - _____________001 (Shader) [schemas: NodeDefAPI]
      - uvmap (Shader) [schemas: NodeDefAPI]
  - buhongbei01___Porcelain_caps (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
  - CompleteMap___hognbei004 (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
      - _____________001 (Shader) [schemas: NodeDefAPI]
      - uvmap (Shader) [schemas: NodeDefAPI]
  - Stone___ground____satin_reflection (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
      - _____________001 (Shader) [schemas: NodeDefAPI]
      - uvmap (Shader) [schemas: NodeDefAPI]
  - CompleteMap___hbdimian_edge (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
      - _____________001 (Shader) [schemas: NodeDefAPI]
      - uvmap (Shader) [schemas: NodeDefAPI]
  - boli___Smoked_glass (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
  - buhognbeilangan___Graphite_rails (Material)
    - preview (Scope)
      - _________BSDF (Shader) [schemas: NodeDefAPI]
- Node_7 (Xform)
  - lhj (Xform)
    - lhj (Mesh, verts=36667, faces=13922)
- Node_9 (Xform)
  - hognbei000 (Xform)
    - hognbei000 (Mesh, verts=2324, faces=941)
- Node_11 (Xform)
  - hognbei001 (Xform)
    - hognbei001 (Mesh, verts=1385, faces=675)
- Node_13 (Xform)
  - hognbei002 (Xform)
    - hognbei002 (Mesh, verts=3199, faces=1399)
- Node_19 (Xform)
  - hognbei005 (Xform)
    - hognbei005 (Mesh, verts=3347, faces=1620)
- Node_21 (Xform)
  - hognbei006 (Xform)
    - hognbei006 (Mesh, verts=3413, faces=1428)
- Node_23 (Xform)
  - buhongbei01 (Xform)
    - buhongbei01 (Mesh, verts=2699, faces=1264)
- Node_17 (Xform)
  - hognbei004 (Xform)
    - hognbei004 (Mesh, verts=2349, faces=1200)
- Node_1 (Xform)
  - hbdimian (Xform)
    - hbdimian (Mesh, verts=615, faces=260)
      - Stone___ground____satin_reflection (GeomSubset)
      - CompleteMap___hbdimian_edge (GeomSubset)
- Node_3 (Xform)
  - boli (Xform)
    - boli (Mesh, verts=19992, faces=7704)
- Node_5 (Xform)
  - buhognbeilangan (Xform)
    - buhognbeilangan (Mesh, verts=38, faces=16)
```
