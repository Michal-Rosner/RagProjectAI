# Angular Project Docs RAG Assistant

מערכת שאלות ותשובות חכמה (Agentic RAG) המבוססת על **LlamaIndex Workflows**, **Cohere** ו-**Pinecone**.  
המערכת מנתחת קבצי תיעוד טכניים (Markdown) שנוצרו עבור פרויקט `Angular_Learning_center` על ידי כלי פיתוח שונים (`Claude Code` ו-`GitHub Copilot`), ומשלבת חיפוש סמנטי עם שליפה מובנית.

## ארכיטקטורה ותהליך העבודה
1. **אינדוקס וקטורי (`ingest.py`):** טעינת קבצי ה-`.md`, חלוקה למקטעים, יצירת Embeddings עם `Cohere (embed-multilingual-v3.0)` ושמירה באינדקס של **Pinecone**.
2. **חילוץ מידע מובנה (`schema.py` + `extract.py`):** חילוץ אוטומטי של החלטות טכניות (`decisions`), כללי פיתוח (`rules`) ואזהרות (`warnings`) לקובץ `extracted_data.json` באמצעות Pydantic ו-`LLMTextCompletionProgram`.
3. **ניתוב ותשאול (`app.py`):**
   - **Router (`LLMSingleSelector`):** מנתב כל שאלה של המשתמש למסלול המתאים.
   - **מסלול שליפה מובנית:** ממיר את השאלה לפרמטרי סינון (`StructuredFilter`), מסנן מתוך `extracted_data.json` ומנסח תשובה בעברית.
   - **מסלול חיפוש סמנטי:** שולף מקטעים רלוונטיים מ-Pinecone (כולל מנגנון Retry אוטומטי והרחבת סף דמיון) ומנסח תשובה.
4. **תרשים זרימה:** מצורף בקובץ `workflow_diagram.html`.

## דרישות והתקנה
1. התקנת חבילות באמצעות `uv`:
   ```bash
   uv sync
   ```
2. יצירת קובץ `.env` בתיקיית השורש עם המפתחות הבאים:
   ```env
   COHERE_API_KEY=your_cohere_api_key
   PINECONE_API_KEY=your_pinecone_api_key
   PINECONE_INDEX_NAME=agentic-docs-vec
   ```

## הוראות הרצה
1. **הרצת אינדוקס ל-Pinecone (חד-פעמי):**
   ```bash
   uv run python ingest.py
   ```
2. **חילוץ נתונים מובנים ל-JSON (חד-פעמי):**
   ```bash
   uv run python extract.py
   ```
3. **הפעלת ממשק הצ'אט (Gradio):**
   ```bash
   uv run python app.py
   ```
   לאחר ההרצה יש להיכנס לכתובת המקומית המוצגת בטרמינל (`http://127.0.0.1:7860`).

## דוגמאות לשאלות שה-Agent יודע לענות עליהן

### שאלות לשליפה מובנית (`extracted_data.json`)
* *"תן לי את כל האזהרות (warnings) שנמצאו בתיעוד הפרויקט"*
* *"אילו החלטות טכניות התקבלו לגבי עיצוב ו-CSS?"*
* *"מה הכללים וההנחיות שמוגדרים עבור GitHub Copilot?"*
* *"סכם לי את כל ההחלטות של Claude Code בפרויקט"*

### שאלות לחיפוש סמנטי (`Pinecone`)
* *"איך עובדת הקומפוננטה של פרטי קורס ואיך היא שולפת את המזהה מה-URL?"*
* *"איך בנוי הניווט (Routing) באפליקציה ומה קורה כשנכנסים לנתיב לא קיים?"*
* *"איך מטופל נושא ה-SSR (Server-Side Rendering) בפרויקט?"*
