# 舵机功能合入阶段（Agent1.7.0）

日期：2026-11-23；代码合入和候选构建完成，未部署。

保留朋友的分组卡片、滑块与中位交互，底层仍由独立工厂选择驱动；旧ZELUX_ROBOTD_SERVO旁路不启用。hal/robotd_servo.py仅为兼容导入，不提供全局servoDebug协议。robotd终身独占UART。

新增servo.goal、servo.center_plan、servo.center、servo.center_undo分发到所选独立驱动。基础ServoDriver保持稳定；ServoCenterDriver/ServoCenterDevice是可选扩展，状态发布capabilities，旧或第三方驱动缺能力就禁用并明确拒绝，不回退直连串口。

中位动作先固定支撑并显式卸力；先持久化备份，再使用API39 set_offset compare-and-set。连续成功标定保留第一份原偏移；失败/中断不覆盖备份；恢复需再次确认。执行和撤销均不自动加力。主控事务与边界以zelux-robotd/docs/design/servo-studio-session.md为唯一机制说明。

组合HAL转发单目标、批量速度、偏移、中心备份/执行/恢复；生产和内置后备一致使用符号-幅值偏移。姿势按servo ID定义，实际方向取主控配置；不把全部关节一律取负，也不把模型草稿等同于已写入主控。

配套：Studio1.4.0、独立驱动1.5.0、API39 robotd/robotctl。测试入口包括test_servo_proto、test_servo_robotd_proxy、test_servo_merged_features；有独立包时两份实现都跑。当前定向92通过；全量Linux250通过/2个既有fan夹具失败，未修改fan业务来掩盖失败。

50Hz舵机页广播为界面推送节奏，实际维护原始总线反馈沿用约2Hz受限轮询，不能宣称50Hz物理反馈。更高频率需要另行压测总线与控制环。
