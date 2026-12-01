#pip install -r requirements.txt

# Exemplo de consulta buscando os 5 itens mais parecidos com um vetor de busca
import psycopg2
import os
from google import genai
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

DB_URI = os.getenv("NEONTECH")

conn = psycopg2.connect(DB_URI)
cur = conn.cursor()

# Reseta a transação se o código falhou
conn.rollback()


#LOCAL IMPUT------------------------------------------------

pergunta = input('Digite sua pergunta:')
#pergunta

#LOCAL IMPUT------------------------------------------------



resposta = client.models.embed_content(
    model="models/gemini-embedding-001",
    contents=pergunta
)
# 3. Definição da variável: converte a pergunta no vetor de busca
vetor_da_busca = resposta.embeddings[0].values

# 4. Executa a busca no pgvector usando a distância de cosseno dos vetores e keyword
cur.execute(
    """
    WITH vector_matches AS (
        SELECT chunk_id, document_id, page, section, text,
               ROW_NUMBER() OVER (ORDER BY embeddings <=> %s::vector) as rank_v
        FROM documentos
        ORDER BY embeddings <=> %s::vector
        LIMIT 20
    ),
    keyword_matches AS (
        SELECT chunk_id, document_id, page, section, text,
               ROW_NUMBER() OVER (ORDER BY ts_rank(search_vector, plainto_tsquery('portuguese', unaccent(%s))) DESC) as rank_k
        FROM documentos
        WHERE search_vector @@ plainto_tsquery('portuguese', unaccent(%s))
        LIMIT 20
    )
    SELECT 
        COALESCE(v.chunk_id, k.chunk_id) AS chunk_id,
        COALESCE(v.document_id, k.document_id) AS document_id,
        COALESCE(v.page, k.page) AS page,
        COALESCE(v.section, k.section) AS section,
        COALESCE(v.text, k.text) AS text,
        (
            COALESCE(1.0 / (60 + v.rank_v), 0.0) + 
            COALESCE(1.0 / (60 + k.rank_k), 0.0)
        ) AS rrf_score
    FROM vector_matches v
    FULL OUTER JOIN keyword_matches k ON v.chunk_id = k.chunk_id
    ORDER BY rrf_score DESC
    LIMIT 5;
    """,
    (vetor_da_busca, vetor_da_busca, pergunta, pergunta)
)

# 3. Recupera os resultados
resultados = cur.fetchall()

for linha in resultados:
    print(f"chunk_id: {linha[0]}")
    print(f"Document_id: {linha[1]}")
    print(f"Page: {linha[2]}")
    print(f"Section: {linha[3]}")
    print(f"Score RRF: {linha[5]:.4f}")
    print("-" * 30)