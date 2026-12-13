import os
import json
from typing import Literal, Optional
from pydantic import BaseModel, Field
import gradio as gr
from dotenv import load_dotenv
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex, Settings, get_response_synthesizer
from llama_index.core.tools import ToolMetadata
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.program import LLMTextCompletionProgram
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.llms.cohere import Cohere
from llama_index.core.schema import NodeWithScore
from llama_index.core.llms import ChatMessage
from llama_index.core.workflow import (
    Workflow,
    step,
    Context,
    Event,
    StartEvent,
    StopEvent,
)

load_dotenv()

# 1. הגדרת מודל ה-Embedding (search_query כי זו שאלה)
Settings.embed_model = CohereEmbedding(
    api_key=os.getenv("COHERE_API_KEY"),
    model_name="embed-multilingual-v3.0",
    input_type="search_query",
)

# 2. הגדרת מודל השפה של Cohere
Settings.llm = Cohere(
    api_key=os.getenv("COHERE_API_KEY"),
    model="command-r7b-12-2024",
    timeout=120.0,
)

# 3. התחברות לאינדקס הקיים ב-Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pinecone_index = pc.Index(os.getenv("PINECONE_INDEX_NAME", "agentic-docs-vec"))
vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

# 4. טעינת הנתונים המובנים שחולצו לקובץ JSON
with open("extracted_data.json", "r", encoding="utf-8") as f:
    EXTRACTED_DATA = json.load(f)


# 5. הגדרת סכמת שאילתת הסינון עבור הנתונים המובנים
class StructuredFilter(BaseModel):
    """שאילתת סינון לשליפת החלטות, כללים או אזהרות מקובץ ה-JSON."""
    category: Literal["decisions", "rules", "warnings", "all"] = Field(
        description="הקטגוריה המבוקשת: decisions (החלטות), rules (כללים/הנחיות), warnings (אזהרות/רגישויות), או all אם מבקשים הכול."
    )
    tool: Optional[str] = Field(
        default=None,
        description="שם הכלי אם צוין בשאלה ('Claude Code' או 'GitHub Copilot'), אחרת None."
    )
    keyword: Optional[str] = Field(
        default=None,
        description="מילת מפתח באנגלית לסינון נושא ספציפי (למשל 'routing', 'styling', 'RTL', 'SSR'), או None אם מבקשים רשימה מלאה."
    )


# תוכנית LLM להפיכת שאלת המשתמש לפרמטרי סינון מובנים
query_builder_program = LLMTextCompletionProgram.from_defaults(
    output_cls=StructuredFilter,
    prompt_template_str=(
        "נתח את שאלת המשתמש והמר אותה לפרמטרי סינון עבור מאגר ההחלטות, הכללים והאזהרות של הפרויקט.\n"
        "שים לב: מילות המפתח במאגר כתובות באנגלית, לכן אם המשתמש שואל בעברית על נושא (כמו עיצוב, ניתוב, טפסים), "
        "תרגם את מילת המפתח לאנגלית (למשל styling, routing, forms) או השאר None אם זו בקשה לרשימה כללית.\n\n"
        "שאלת המשתמש: {query}"
    ),
    llm=Settings.llm,
)

# הגדרת אפשרויות הניתוב עבור LlamaIndex Router (LLMSingleSelector)
ROUTER_CHOICES = [
    ToolMetadata(
        name="structured_data_search",
        description=(
            "מתאים לשאלות שמבקשות רשימה, ספירה, סיכום או סינון של החלטות טכניות (decisions), "
            "כללי פיתוח והנחיות (rules), או אזהרות ואזורים רגישים (warnings) בפרויקט, "
            "או שאלות לפי כלי ספציפי (Claude Code / GitHub Copilot)."
        ),
    ),
    ToolMetadata(
        name="semantic_vector_search",
        description=(
            "מתאים לשאלות הסבר פתוחות על ארכיטקטורה, זרימת נתונים, איך קומפוננטה או שירות עובדים, "
            "או שאלות טכניות כלליות על מימוש הקוד בפרויקט."
        ),
    ),
]
router_selector = LLMSingleSelector.from_defaults(llm=Settings.llm)


# 6. הגדרת ה-Events של ה-Workflow
class QueryValidatedEvent(Event):
    query: str


class SemanticSearchEvent(Event):
    query: str


class StructuredSearchEvent(Event):
    query: str


class RetryRetrievalEvent(Event):
    query: str


class NodesReadyEvent(Event):
    query: str
    nodes: list[NodeWithScore]


# 7. הגדרת ה-Workflow המשולב (Router + Semantic + Structured)
class RAGWorkflow(Workflow):

    @step
    async def validate_query(
        self, ctx: Context, ev: StartEvent
    ) -> QueryValidatedEvent | StopEvent:
        query = (ev.get("query") or "").strip()

        if len(query) < 2:
            return StopEvent(
                result="אנא הקלידי שאלה ברורה (לפחות 2 תווים) כדי שאוכל לחפש בתיעוד."
            )

        await ctx.store.set("retry_count", 0)
        return QueryValidatedEvent(query=query)

    @step
    async def route_query(
        self, ctx: Context, ev: QueryValidatedEvent
    ) -> SemanticSearchEvent | StructuredSearchEvent:
        # שימוש ב-LlamaIndex Selector לבחירת אסטרטגיית החיפוש
        selector_result = router_selector.select(ROUTER_CHOICES, query=ev.query)
        chosen_index = selector_result.selections[0].index
        chosen_tool = ROUTER_CHOICES[chosen_index].name

        print(f"[Router] נבחר מסלול: {chosen_tool} | סיבה: {selector_result.selections[0].reason}")

        if chosen_tool == "structured_data_search":
            return StructuredSearchEvent(query=ev.query)
        return SemanticSearchEvent(query=ev.query)

    # --- מסלול א': שליפה מובנית מתוך extracted_data.json ---
    @step
    async def query_structured_data(
        self, ctx: Context, ev: StructuredSearchEvent
    ) -> StopEvent:
        # שלב 1: ה-LLM יוצר שאילתת סינון מובנית בהתאם לסכמה
        structured_filter: StructuredFilter = query_builder_program(query=ev.query)
        print(f"[Structured Filter] {structured_filter.model_dump()}")

        items_dict = EXTRACTED_DATA.get("items", {})
        categories = (
            ["decisions", "rules", "warnings"]
            if structured_filter.category == "all"
            else [structured_filter.category]
        )

        matched_items = []
        for cat in categories:
            for item in items_dict.get(cat, []):
                # סינון לפי כלי (אם צוין)
                if structured_filter.tool:
                    item_tool = item.get("source", {}).get("tool", "").lower()
                    if structured_filter.tool.lower() not in item_tool:
                        continue

                # סינון לפי מילת מפתח (אם צוינה)
                if structured_filter.keyword:
                    kw = structured_filter.keyword.lower()
                    item_text = json.dumps(item, ensure_ascii=False).lower()
                    if kw not in item_text:
                        continue

                matched_items.append({"type": cat, **item})

        # שלב 2: שליחת תוצאות השאילתה ל-LLM להכנת תשובה סופית למשתמש
        if not matched_items:
            return StopEvent(
                result="לא נמצאו פריטים תואמים לשאילתה המובנית בנתוני הפרויקט."
            )

        synthesis_prompt = (
            f"המשתמש שאל: '{ev.query}'\n"
            f"להלן הנתונים המובנים שנשלפו ממאגר התיעוד של הפרויקט (JSON):\n"
            f"{json.dumps(matched_items, ensure_ascii=False, indent=2)}\n\n"
            f"נסח תשובה ברורה, מסודרת ומדויקת בעברית המבוססת אך ורק על הנתונים האלו. "
            f"ציין עבור כל פריט את הכלי והקובץ שממנו הוא נלקח."
        )
        final_answer = Settings.llm.chat([ChatMessage(role="user", content=synthesis_prompt)])
        return StopEvent(result=final_answer.message.content)

    # --- מסלול ב': חיפוש סמנטי ב-Pinecone (הקוד הקיים שלך) ---
    @step
    async def retrieve_and_filter(
        self, ctx: Context, ev: SemanticSearchEvent | RetryRetrievalEvent
    ) -> NodesReadyEvent | RetryRetrievalEvent | StopEvent:
        is_retry = isinstance(ev, RetryRetrievalEvent)

        top_k = 8 if is_retry else 4
        cutoff = 0.25 if is_retry else 0.35

        retriever = index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(ev.query)

        processor = SimilarityPostprocessor(similarity_cutoff=cutoff)
        filtered_nodes = processor.postprocess_nodes(nodes)

        if not filtered_nodes:
            retry_count = await ctx.store.get("retry_count", default=0)
            if retry_count == 0:
                await ctx.store.set("retry_count", 1)
                return RetryRetrievalEvent(query=ev.query)
            return StopEvent(
                result="לא מצאתי מידע רלוונטי לשאלה הזו בתיעוד הפרויקט."
            )

        return NodesReadyEvent(query=ev.query, nodes=filtered_nodes)

    @step
    async def synthesize_response(self, ctx: Context, ev: NodesReadyEvent) -> StopEvent:
        response_synthesizer = get_response_synthesizer(
            response_mode=ResponseMode.COMPACT
        )
        response = response_synthesizer.synthesize(
            ev.query,
            nodes=ev.nodes
        )
        return StopEvent(result=str(response))


rag_workflow = RAGWorkflow(timeout=120, verbose=True)


async def ask_docs(message, history):
    result = await rag_workflow.run(query=message)
    return str(result)


demo = gr.ChatInterface(
    fn=ask_docs,
    title="Angular Project Docs Assistant",
    description="שאלי כל שאלה על ארכיטקטורת הפרויקט, החלטות טכניות, כללים או אזהרות.",
)

if __name__ == "__main__":
    demo.launch()