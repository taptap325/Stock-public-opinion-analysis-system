# 股票舆情分析系统

基 于 **LangGraph + LangChain** 的多智能体股票舆情分析系统。系统从网络实时收集金融新闻和股票数据，通过 6 个专业 AI Agent 协作分析，生成包含未来走势、价格区间、投资建议的综合分析报告。

## 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                   LangGraph StateGraph                  │
│                                                         │
│  ┌─────────────┐  ┌──────────────┐                      │
│  │ 📰 新闻采集  │  │ 📊 行情数据   │  阶段一: 数据采集    │
│  │  Agent      │  │   Agent      │  (并行)              │
│  └──────┬──────┘  └──────┬───────┘                      │
│         └───────┬────────┘                              │
│  ┌──────────────▼───────────────┐                       │
│  │                              │                       │
│  │  ┌───────────┐ ┌──────────┐  │                       │
│  │  │ 🧠 舆情   │ │ 📈 技术  │  │  阶段二: 智能分析     │
│  │  │ 分析Agent │ │ 分析Agent│  │  (并行)              │
│  │  └─────┬─────┘ └────┬─────┘  │                       │
│  │        └──────┬─────┘        │                       │
│  └───────────────┼──────────────┘                       │
│           ┌──────▼──────┐                               │
│           │ ⚠️ 风险评估  │  阶段三: 风险评估             │
│           │   Agent     │                               │
│           └──────┬──────┘                               │
│           ┌──────▼──────┐                               │
│           │ 📝 报告生成  │  阶段四: 生成报告             │
│           │   Agent     │                               │
│           └─────────────┘                               │
└─────────────────────────────────────────────────────────┘
```

## 多智能体说明

| Agent | 职责 | 技术实现 |
|-------|------|----------|
| **新闻采集 Agent** | 从新浪财经/东方财富/财联社/Yahoo Finance 收集最新新闻 | requests + BeautifulSoup |
| **行情数据 Agent** | 获取股票历史行情、实时报价、基本面数据 | yfinance |
| **舆情分析 Agent** | 分析新闻情感倾向，提取关键主题和事件 | LLM (ChatOpenAI) |
| **技术分析 Agent** | 计算 MA/RSI/MACD/布林带等技术指标 | pandas + 自研算法 |
| **风险评估 Agent** | 综合舆情+技术面评估投资风险等级 | LLM (ChatOpenAI) |
| **报告生成 Agent** | 汇总所有分析，生成结构化投资报告 | LLM (ChatOpenAI) |

所有 Agent 通过 **LangGraph StateGraph** 编排，共享 `AnalysisState` 状态，实现数据流转和协作分析。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的 API Key
```

`.env` 文件内容：
```
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
DEFAULT_MODEL=gpt-4o-mini
DEFAULT_MARKET=us
```

> 支持任何兼容 OpenAI API 的服务（如 DeepSeek、月之暗面等），只需修改 `OPENAI_BASE_URL` 和 `DEFAULT_MODEL`。

### 3. 运行分析

```bash
# 分析美股
python main.py --stock AAPL --market us      # 苹果
python main.py --stock TSLA                   # 特斯拉
python main.py -s NVDA -m us                  # 英伟达

# 分析A股
python main.py --stock 600519 --market cn     # 贵州茅台
python main.py -s 000001 -m cn               # 平安银行

# 不保存文件，只在终端显示
python main.py -s AAPL --no-save
```

### 4. 查看报告

分析报告会自动保存到 `output/` 目录，格式为 Markdown。

## 生成报告包含

1. **股票概览** — 基本信息、所属行业、市值
2. **市场行情分析** — 当前价格、涨跌情况、成交量
3. **技术面分析** — MA/RSI/MACD/布林带指标解读、趋势判断
4. **舆情与消息面分析** — 新闻情感分布、关键事件、市场情绪
5. **风险评估** — 风险等级、风险因素、积极因素
6. **未来走势预测** — 短期/中期价格区间预测
7. **投资建议** — 操作建议、仓位建议、止盈止损位
8. **综合评分** — 多维度评分表

## 技术栈

- **LangGraph** — 多智能体工作流编排（StateGraph）
- **LangChain + langchain-openai** — LLM 集成
- **yfinance** — 股票行情数据（免费）
- **pandas** — 数据处理
- **requests + BeautifulSoup** — 新闻网页抓取
- **rich** — 终端美化输出

## 项目结构

```
├── main.py                  # CLI 入口
├── config.py                # 配置管理
├── requirements.txt         # 依赖
├── .env.example             # 环境变量模板
├── agents/
│   ├── state.py             # 共享状态定义 (TypedDict)
│   ├── graph.py             # LangGraph 工作流
│   ├── news_agent.py        # 新闻采集 Agent
│   ├── market_agent.py      # 行情数据 Agent
│   ├── sentiment_agent.py   # 舆情分析 Agent
│   ├── technical_agent.py   # 技术分析 Agent
│   ├── risk_agent.py        # 风险评估 Agent
│   └── report_agent.py      # 报告生成 Agent
├── tools/
│   ├── news_tools.py        # 新闻抓取工具
│   ├── stock_tools.py       # 股票数据工具
│   └── analysis_tools.py    # 技术分析工具
├── utils/
│   └── helpers.py           # 辅助函数
└── output/                  # 报告输出目录
```

## 免责声明

本系统生成的分析报告由 AI 自动生成，仅供学习和参考，**不构成任何投资建议**。投资有风险，入市需谨慎。
