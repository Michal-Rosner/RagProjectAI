import os
import json
import time
from datetime import datetime, timezone
from dotenv import load_dotenv
from llama_index.llms.cohere import Cohere
from llama_index.core.program import LLMTextCompletionProgram
from schema import ExtractedItems
from ingest import load_all_markdown_docs

load_dotenv()

llm = Cohere(
    api_key=os.getenv("COHERE_API_KEY"),
    model="command-r7b-12-2024",
    max_retries=1,
    timeout=120.0,
)
prompt_template_str = (
    "חלץ מתוך מסמך התיעוד הבא את כל ההחלטות הטכניות (decisions), "
    "הכללים/ההנחיות (rules) והאזהרות/הרגישויות (warnings).\n"
    "הקפד לחלץ רק עובדות שמופיעות במפורש בטקסט. "
    "הגדר עבור כל פריט source.tool='{tool_name}' ו-source.file='{file_path}'.\n"
    "החזר אך ורק JSON תקין התואם לסכמה.\n\n"
    "תוכן המסמך ({file_name}):\n{doc_text}"
)

program = LLMTextCompletionProgram.from_defaults(
    output_cls=ExtractedItems,
    prompt_template_str=prompt_template_str,
    llm=llm,
)

# 2. טעינת המסמכים
documents = load_all_markdown_docs()

all_decisions = []
all_rules = []
all_warnings = []
sources_list = []

# 3. מעבר על כל מסמך וחילוץ מובנה
for doc in documents:
    tool_name = doc.metadata.get("tool", "project_docs")
    file_path = doc.metadata.get("source_path", "unknown.md")
    file_name = doc.metadata.get("file_name", "unknown.md")
    last_mod = datetime.now(timezone.utc).isoformat()

    sources_list.append({
        "tool": tool_name,
        "root_path": os.path.dirname(file_path),
        "files": [{"path": file_path, "last_modified": last_mod}]
    })

    print(f"מחלץ מידע מתוך: [{tool_name}] {file_name} ({len(doc.text)} תווים)...")
    extracted: ExtractedItems = program(
        tool_name=tool_name,
        file_path=file_path,
        file_name=file_name,
        doc_text=doc.text,
    )

    all_decisions.extend([d.model_dump() for d in extracted.decisions])
    all_rules.extend([r.model_dump() for r in extracted.rules])
    all_warnings.extend([w.model_dump() for w in extracted.warnings])
    time.sleep(2)

# 4. הרכבת מבנה ה-JSON המלא ושמירה לקובץ
final_output = {
    "schema_version": "1.0",
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "sources": sources_list,
    "items": {
        "decisions": all_decisions,
        "rules": all_rules,
        "warnings": all_warnings,
    },
}

with open("extracted_data.json", "w", encoding="utf-8") as f:
    json.dump(final_output, f, ensure_ascii=False, indent=2)

print(
    f"החילוץ הושלם! נשמרו {len(all_decisions)} החלטות, "
    f"{len(all_rules)} כללים ו-{len(all_warnings)} אזהרות בקובץ extracted_data.json."
)