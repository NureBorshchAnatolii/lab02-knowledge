#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."

LOGS="logs"
TRACES="../docs/traces"
mkdir -p "$LOGS" traces "$TRACES"

if [ ! -f .env ]; then
  echo "Створіть .env за зразком .env.example і вкажіть GEMINI_API_KEY та GEMINI_MODEL" >&2
  exit 1
fi

run() {
  local name="$1"
  shift
  echo
  echo "=== $name"
  "$@" 2>&1 | tee "$LOGS/$name.log"
}

agent_trace() {
  local number="$1"
  local question="$2"
  run "agent_$number" uv run python main.py "$question"
  local latest
  latest="$(ls -t traces/trace_*.json | head -1)"
  cp "$latest" "$TRACES/trace_$number.json"
}

run 01_pytest uv run pytest -q
run 02_check_vault uv run python -m kb.check_vault
run 03_index_rebuild uv run python -m kb.indexer --rebuild
run 04_index_again uv run python -m kb.indexer
run 05_incremental uv run python -m experiment.incremental_demo
run 06_search_tag uv run python -m kb.search "Що таке метод STAR?" --tag каркас-відповіді
run 07_eval_retrieval uv run python -m eval.eval_retrieval

agent_trace 1 "Чим поведінкове питання відрізняється від ситуаційного і яке з них точніше передбачає успішність?"
agent_trace 2 "Перелічи всі сім кроків розв'язання coding-задачі на співбесіді в правильному порядку."
agent_trace 3 "Як у моєму проєкті Menterview AI-воркери з'єднані з бекендом і як сервіс опубліковано в інтернеті?"

run 11_citations uv run python -m eval.citations "$TRACES/trace_1.json" "$TRACES/trace_2.json" "$TRACES/trace_3.json"
run 12_experiment uv run python -m experiment.run_experiment

echo
echo "Готово. Логи: $LOGS/, трасування для звіту: $TRACES/, таблиці: eval/*.md, experiment/results/*.md"
echo "Просунуті кроки (за бажанням):"
echo "  uv run python -m eval.compare_models"
echo "  uv run python -m experiment.injection"
