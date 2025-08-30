from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

def section(title: str):
    console.rule(f"[bold cyan]{title}[/bold cyan]")

def say(agent: str, text: str):
    console.print(Panel.fit(text, title=f"[bold]{agent}[/bold]", border_style="green"))

def table_from_sources(sources):
    t = Table(title="Web Sources", expand=True)
    t.add_column("Rank", style="bold")
    t.add_column("Title")
    t.add_column("URL")
    for i, s in enumerate(sources, 1):
        t.add_row(str(i), s.get("title",""), s.get("link",""))
    console.print(t)
