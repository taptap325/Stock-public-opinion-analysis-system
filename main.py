"""Stock Sentiment Analysis System - CLI Entry Point.

Usage:
    python main.py --stock AAPL --market us
    python main.py --stock 600519 --market cn
    python main.py -s TSLA
"""

import argparse
import os
import sys
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from config import OPENAI_API_KEY, DEFAULT_MARKET, OUTPUT_DIR
from agents.graph import run_analysis

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="股票舆情分析系统 - 基于多智能体的股票综合分析工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --stock AAPL --market us    # 分析苹果公司（美股）
  python main.py --stock TSLA                # 分析特斯拉（默认美股）
  python main.py --stock 600519 --market cn  # 分析贵州茅台（A股）
  python main.py -s 000001 -m cn             # 分析平安银行（A股）
        """,
    )
    parser.add_argument(
        "-s", "--stock",
        required=True,
        help="股票代码 (如: AAPL, TSLA, 600519, 000001)",
    )
    parser.add_argument(
        "-m", "--market",
        default=DEFAULT_MARKET,
        choices=["us", "cn"],
        help="市场类型: us=美股, cn=A股 (默认: %(default)s)",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="报告输出文件路径 (默认: output/<stock>_<date>.md)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="不保存报告到文件，只输出到终端",
    )

    args = parser.parse_args()

    # Validate API key
    if not OPENAI_API_KEY:
        console.print(
            Panel(
                "[bold red]错误: 未配置 OPENAI_API_KEY[/bold red]\n\n"
                "请按以下步骤配置:\n"
                "1. 复制 .env.example 为 .env\n"
                "2. 在 .env 中填写你的 API Key\n\n"
                "   cp .env.example .env\n"
                "   # 编辑 .env 文件，填入 OPENAI_API_KEY\n\n"
                "也支持任何兼容 OpenAI API 的服务，\n"
                "只需同时配置 OPENAI_BASE_URL 即可。",
                title="配置错误",
                border_style="red",
            )
        )
        sys.exit(1)

    # Show startup banner
    console.print()
    console.print(
        Panel(
            f"[bold cyan]股票舆情分析系统[/bold cyan]\n"
            f"基于 LangGraph + LangChain 的多智能体分析引擎\n\n"
            f"分析目标: [bold]{args.stock}[/bold] "
            f"({'A股' if args.market == 'cn' else '美股'})\n"
            f"分析时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            title="🚀 启动分析",
            border_style="cyan",
        )
    )

    # Run the analysis
    try:
        result = run_analysis(args.stock, args.market)
    except KeyboardInterrupt:
        console.print("\n[yellow]分析已取消[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[bold red]分析过程出错: {e}[/bold red]")
        sys.exit(1)

    # Display report
    report = result.get("report", "")
    if not report:
        console.print("[bold red]未能生成分析报告[/bold red]")
        if result.get("errors"):
            for err in result["errors"]:
                console.print(f"  [red]• {err}[/red]")
        sys.exit(1)

    console.print("\n")
    console.print(Panel("分析完成，以下是综合分析报告", style="bold green"))
    console.print()
    console.print(Markdown(report))

    # Save report
    if not args.no_save:
        output_path = args.output
        if not output_path:
            date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{args.stock}_{date_str}.md"
            output_path = os.path.join(OUTPUT_DIR, filename)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)
        console.print(f"\n[green]✅ 报告已保存至: {output_path}[/green]")

    # Show agent communication log
    if result.get("agent_messages"):
        console.print("\n")
        console.print(
            Panel("[bold]Agent 通信日志[/bold]", border_style="dim")
        )
        for msg in result["agent_messages"]:
            console.print(
                f"  [dim]• [{msg.get('agent', '?')}][/dim] {msg.get('message', '')}"
            )

    # Show errors if any
    if result.get("errors"):
        console.print("\n[yellow]⚠ 分析过程中出现以下问题:[/yellow]")
        for err in result["errors"]:
            console.print(f"  [yellow]• {err}[/yellow]")

    console.print()


if __name__ == "__main__":
    main()
