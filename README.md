# Longterm Renewable Power Forecasting

创建时间：2026-06-08 12:11:41 UTC

这个仓库保存了一个中长期新能源功率预测流程的三个核心脚本。它更适合作为代码阅读材料，而不是开箱即跑的 Python 包：主流程依赖内部数据平台、数据库配置、天气特征配置 Excel、共享文件目录和若干私有模块。

## 先读什么

不要从最长文件的第一行开始硬读。这个项目的正确入口在 `longerm_rolling_Lyuhong_0520model.py` 的 `if __name__ == "__main__"`，因为那里定义了外部读者最关心的事实：

- `mode`：`train`、`backtest`、`predict` 三种运行意图。
- `query_datetime`：本次训练或预测的基准时间。
- `region`：省份维度。
- `d_n`：模型如何重视不同远期天数。
- `pred_n_end`：预测 horizon 的结束天数，例如 D-10 或 D-15。

读懂这些参数之后，再回到类和函数。否则会把很多日期切分、缓存清理、共享目录复制和预测结果调整误读成杂乱实现。

## 三个文件各自负责什么

`longerm_rolling_Lyuhong_0520model.py`

主编排脚本。它负责从命令行参数出发，获取功率和天气数据，构造训练集，调 Optuna，训练 LightGBM，预测未来多天功率，并把结果写入本地目录或共享目录。文件名里的 `longerm` 保留原始拼写。

`timeseries_feature_engineering.py`

时间序列特征工程工具箱。重点看时间立方特征、连续性检查、滚动统计、滞后特征、过去功率特征，以及根据 Optuna 最优参数重放特征工程的逻辑。

`for_optuna.py`

Optuna study 管理辅助脚本。它处理 study 创建、旧 study 回溯、无完整 trial 时重建、从历史 best trial 继承参数等问题。

## 推荐阅读路线

1. 先读主入口：`longerm_rolling_Lyuhong_0520model.py` 的 `if __name__ == "__main__"`。

   目标不是看语法，而是回答：一个运行任务从哪些参数开始？哪些参数是固定业务假设？哪些目录和文件会被写出？

2. 再读数据入口：`LongtermXGBDataloader.get_data()` 和 `LongtermXGBDataloader.prepare_all_data()`。

   这里能看到数据如何从功率、天气、天气配置和预测 horizon 合并成训练样本。重点追踪四列：`forecast_date`、`info_date`、`d_n`、`hour`。

3. 接着读数据泄漏防线：`LongtermXGBDataloader.prepare_data()` 和主入口里针对 `forecast_target` 的日期截断。

   这部分是业务规则，不是清洗细节。它决定模型在某个预测日真正能看到哪些功率数据，哪些 `y` 必须置空，哪些未来信息不能进入训练集。

4. 然后读调参：`LongtermAlgorithm.tuning()`、`LongtermAlgorithm.objective()`、`LongtermAlgorithm.fit_train()`。

   `objective()` 不只是 LightGBM 参数搜索。它同时搜索特征工程策略：是否保留立方特征、不同周期 rolling window、lag 深度、过去功率均值和标准差等。

5. 再读预测：`LongtermAlgorithm.predict()`。

   重点看它如何找到历史 study、如何用 best params 重放特征工程、为什么会训练多个模型版本，以及结果如何经过 `adjust_predicition()` 后落盘。

6. 最后读 `timeseries_feature_engineering.py` 和 `for_optuna.py`。

   到这一步再读工具函数，才知道每个函数服务的是调参、训练、预测还是可观测性。

## 主流程心智模型

```text
CLI 参数
  -> 计算任务语义：省份、预测目标、预测类型、d_n、horizon、模式
  -> 获取功率数据和天气数据
  -> 合并为 train_df
  -> 时间特征、节气特征、立方特征
  -> 连续性检查和日期泄漏检查
  -> Optuna 搜索特征工程参数和 LightGBM 参数
  -> 根据历史 best params 重放特征工程
  -> 训练预测模型
  -> 调整预测结果
  -> 写出本地文件并复制到共享目录
```

## 最容易误读的地方

- `d_n` 不是普通过滤条件。它影响验证权重、训练阶段是否设置特定 `d_n` 验证集，以及最后模型更偏向哪段 horizon。
- `forecast_date` 和 `info_date` 不能混用。前者是预测发起日或样本归属日，后者是实际功率或天气对应日期。
- `forecast_target == 1` 与 `forecast_target == 2` 的数据可见性不同。日前功率和实际功率的截断边界不一样。
- 主脚本内保留了若干特征工程函数副本。调参阶段主要通过 `tfe.*` 调用 `timeseries_feature_engineering.py`；预测阶段的 `add_features_from_bestParams()` 也会再调用 `tfe.*` 重放最优特征策略。
- `for_optuna.py` 里的历史 study 回溯是冷启动策略。没有可用历史 study 时会创建新 study；有历史 best trial 时会把参数 enqueue 到新 study。
- 代码会写出大量 CSV、SQLite study、日志、模型文件和共享目录副本。这些副作用是运行协议的一部分，不是纯函数式库。

## 运行边界

这个仓库缺少以下内部依赖，所以不能在公开环境直接运行完整主流程：

- `auto_data`
- `database`
- `lmd_model`
- `calculation_24_jq`
- 内部 `BASE_DIR`、共享目录和 Excel 天气配置文件
- 内部 MySQL 配置名，例如 `mysql_research_test`、`mysql_research_rw`、`mysql_research_backup`

公开依赖见 `requirements.txt`。这些依赖只能覆盖 pandas、Optuna、LightGBM、statsmodels 等通用库，不能替代内部数据平台。

## 给读者的检查问题

- 如果今天预测未来 10 天，训练集最新可见的 `info_date` 应该是哪一天？
- `forecast_target == 1` 和 `forecast_target == 2` 分别允许看到哪些未来或当天数据？
- Optuna 搜索的是单纯模型参数，还是模型参数加特征工程策略？
- 当旧 study 存在但没有 COMPLETE trial 时，代码选择继续、重建还是失败？
- `d_n == "overlap"`、`d_n == "overlap_10"`、`d_n == "mean"` 和整数 `d_n` 的训练含义分别是什么？
- 哪些 CSV 是调试中间产物，哪些是最终预测产物？
- 如果新增省份，必须补哪些数据配置、目录约定和数据库查询逻辑？

## 发布说明

本仓库保留原始脚本形态，只新增阅读说明、公开依赖清单和忽略规则。没有在发布时重构代码逻辑。
