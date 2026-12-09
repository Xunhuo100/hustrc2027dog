# RC2027 Isaac 障碍赛地图

## 打开哪个文件

完整场景：`rc2027_obstacle_map.usda`。USDA 是文本形式的原生 OpenUSD，可直接由 Isaac Sim 打开，无需再转换 URDF。

本包包含 14×6 m 场地、全部八类障碍、静态碰撞、材质、两个启动区、绕桩三个必达区、灯光及俯视相机。`obstacles/` 中八个 USDA 可独立加载。保留整个目录的相对结构；所有网格已内嵌，不依赖原 URDF、STL、Windows 盘符或联网资产。

Isaac Sim 4.5：File → Open，选择完整场景；选择 `/World/Overview` 相机可俯视。地面顶面 Z=0，单位米，Z 向上，重力 9.81 m/s²。障碍均为固定静态碰撞体，未添加机器人。

Isaac Lab 2.0：上传整个目录后，在 IsaacLab 仓库内执行：

```bash
./isaaclab.sh -p /实际目录/RC2027_Isaac_Map/view_isaaclab.py
./isaaclab.sh -p /实际目录/RC2027_Isaac_Map/view_isaaclab.py --probe --steps 1000 --headless
```

第二条做球体落体接触初检，写 `isaac_contact_result.json`；检查高墙、桥、平台、轮胎胎面与孔洞。该脚本已做 Python 语法检查，尚未在 Isaac 运行。GUI 不添加 `--headless`。本包不会启动训练。

在已有单环境的场景构建阶段引用：

```python
import isaaclab.sim as sim_utils
cfg = sim_utils.UsdFileCfg(usd_path='/实际目录/RC2027_Isaac_Map/obstacles/stepping_stones.usda')
cfg.func('/World/SteppingStones', cfg, translation=(0.0, 0.0, 0.0))
```

完整地图自带地面和 PhysicsScene；已有训练环境应使用独立障碍资产，保留自身物理场景和地面，不批量复制灯光或 PhysicsScene。多环境下应使用各环境自己的 prim 路径。复杂场地光线投射观测还需配置 RayCaster 所用网格；加载场景不自动完成传感器接入。

## 赛规尺寸与范围

依据本地《2027年足式机器人挑战赛 V1.0》PDF，第3—6页与第9—10页；官方发布页 https://www.robocon.org.cn/sys-nd/132.html （2026-10-08）。本次能打开官方发布页，但官方附件下载未通过浏览工具，未验证本地 PDF 与在线附件逐字/哈希一致，也未核验全部FAQ。使用文件的 SHA256 写在 `layout_and_validation.json`。

| 障碍 | 已保留的名义几何 |
|---|---|
| 高墙 | 宽800、厚80、高300 mm；顶部钢色视觉面 |
| 限高框架 | 净宽800、净高290、长800 mm；杆厚沿用原CAD 20 mm，不作为赛规规定 |
| 沟壑组合 | L形；两平台800×800×360 mm；两级低台阶深320 mm、高度120/240 mm，平台为第三级360 mm；沟净宽360 mm；坡20° |
| 砖木坑 | L形外轮廓2000×2000 mm、短边1000 mm、护栏150 mm；两区静态碎砖/树皮表面 |
| 轮胎阵 | 8胎、2×4；外径550、内径330、厚165 mm；保留孔洞 |
| 梅花桩 | 两平台800×800×200 mm；六块200 mm立方体；同排净距400、两排净距200、首块距平台100/400 mm；整体中心对称 |
| 绕桩 | 6柱L形；直径100、高100、相邻中心距900 mm；三个直径300 mm必达区 |
| 单木桥 | 长3000、宽400、高100 mm |

场地长14 m、宽6 m，障碍间保守包络净距最小0.8 m，障碍及标记距边界最小约0.6 m（浮点误差约2.4e-8 m）。完整28组障碍间距、逐件边距、位置朝向见 JSON。

赛规明确实际排列顺序与安装位置赛前公布。因此此处位置是符合已知间距约束的训练布局，不是官方最终比赛布局。未把任务赛的挡车杆和物资箱混入本障碍赛场地。

## 明确的仿真假设

这些参数不可称为“赛规精确规定”，已与规则尺寸分开保存：

- 砖木坑填充高度默认100 mm、固定随机种子2027；赛规未给填料高度、砖块形状和具体堆积状态。碎砖为不规则高度的块面，树皮表面颗粒平面边长10—14.8 mm，处于规则10—20 mm范围内；均为静态刚性网格，未模拟松散颗粒移动、压实或树皮软度。边框沿用输入CAD，分隔带附近留安全间隙。需要实物测量后校准。
- 轮胎为刚性外观网格和每胎48个凸碰撞环段，截面简化，圆弦误差约0.59 mm；不模拟充气、橡胶变形和胎纹接触。这是165/70R13名义尺寸近似资产。
- 摩擦系数默认0.8、恢复系数0，无实测依据；钢顶摩擦0.6。视觉颜色参照规则，未提供官方色卡或漆面参数。
- 启动区1位于中心，训练尺寸800×800 mm；障碍赛规则未给该区域尺寸，不能套用任务赛1000×800 mm。绕桩图中上端必达区中心到末柱的距离未标尺寸，本包取400 mm；左端400 mm、拐角外侧横纵各300 mm按图。红线宽12 mm为视觉选择。
- 高墙顶部包钢仅用视觉表面表现，不擅自添加钢板厚度改变墙高。
- 本包标线为无碰撞薄平面；未添加赛规未要求的障碍赛围墙。

## 验证状态

`usd_validation.json` 为 OpenUSD 实际读回检查：引用可解析、网格索引/数值合法、材质绑定有效、静态碰撞存在、主要尺寸/净空/沟宽/坡度、六桩间距、八胎孔洞与胎面、场内间距等已通过。共有442个碰撞prim，826个网格，115668个三角形（含视觉、碰撞、标线和填料）。CPU俯视图为 `map_preview.png`，不是 Isaac 渲染截图。

本机无 Isaac Sim/Lab 运行时；尚未验证 PhysX cooking、接触/摩擦、GPU并行性能和机器人实际通行。运行时检查结果不冒充已通过。建议先用球体初检，再单机器人足端接触检查，最后评估并行环境开销。

地图不等于计分环境。每级台阶和每个小桩具有可定位的独立碰撞prim和 `rc:surfaceId`，可供后续接触统计；必须另外实现入口/出口、S形绕桩、逐级逐桩足底接触、半数足落地失败、180秒计时和计分规则。未把“走过地图”当作规则验收通过。

## 重建

`tools/` 包含生成、回读校验和CPU预览源码。依赖 Python 3.10+、numpy、usd-core；预览另需Pillow。用原始障碍包作为输入：

```bash
python tools/build_station_usd.py --source /原始目录/RC2027_obstacles --output /新的输出目录/RC2027_Isaac_Map --fill-height 0.10
python tools/validate_station_usd.py /新的输出目录/RC2027_Isaac_Map
python tools/preview_station_usd.py /新的输出目录/RC2027_Isaac_Map
```

生成脚本优先从当前工作目录读取 `2027-legged-rules-v1.pdf`，不存在时读取包内 `rules_reference/` 同名文件，用于记录规则哈希；也可用 `--rules /路径/规则.pdf` 指定。布局常量在生成脚本 `LAYOUT` 中；改变后重做间距与净空检查。

接口参考：https://isaac-sim.github.io/IsaacLab/v2.0.0/source/api/lab/isaaclab.sim.html
