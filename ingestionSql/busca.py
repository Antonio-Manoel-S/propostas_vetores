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
import re

# Remove pontuações (?, !, ., ,) para não dar erro de sintaxe no to_tsquery
pergunta_limpa = re.sub(r'[^\w\s]', '', pergunta).strip()

cur.execute(
    r"""
    WITH vector_matches AS (
        SELECT chunk_id, document_id, page, section, text,
               ROW_NUMBER() OVER (ORDER BY embeddings <=> %s::vector) as rank_v
        FROM documentos
        ORDER BY embeddings <=> %s::vector
        LIMIT 20
    ),
    keyword_matches AS (
        SELECT chunk_id, document_id, page, section, text,
               ROW_NUMBER() OVER (
                   ORDER BY ts_rank(
                       search_vector, 
                       to_tsquery('portuguese', regexp_replace(unaccent(%s), '\s+', ' | ', 'g'))
                   ) DESC
               ) as rank_k
        FROM documentos
        WHERE search_vector @@ to_tsquery('portuguese', regexp_replace(unaccent(%s), '\s+', ' | ', 'g'))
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
        ) AS rrf_score,
        v.rank_v,
        k.rank_k
    FROM vector_matches v
    FULL OUTER JOIN keyword_matches k ON v.chunk_id = k.chunk_id
    ORDER BY rrf_score DESC
    LIMIT 5;
    """,
    (vetor_da_busca, vetor_da_busca, pergunta_limpa, pergunta_limpa)
)


# 3. Recupera os resultados
resultados = cur.fetchall()

#for linha in resultados:
#    print(f"chunk_id: {linha[0]}")
#    print(f"Document_id: {linha[1]}")
#    print(f"Page: {linha[2]}")
#    print(f"Section: {linha[3]}")
#    print(f"Score RRF: {linha[5]:.4f}")
#    print("-" * 30)


    # Inicializa o log de execução (Passo 6)
exec_log = {
    "run_id": "run_001",
    "model_id": "gpt-4o", # ou o modelo que estiver usando
    "prompt_version": "v0.1",
    "schema_version": "v0.1",
    "valid_count": 0,
    "invalid_count": 0,
    "failures": []
}
import json
from datetime import datetime
from schema import ProposalSchema, build_output_row

dados_processados = []

#  LOOP DE PROCESSAMENTO
for linha in resultados:
    # Mapeia a linha do SQL para um dicionário de chunk
    chunk_dict = {
        "chunk_id": linha[0],
        "document_id": linha[1],
        "page": linha[2],
        "section": linha[3],
        "text": linha[4],

        "chunk_index": 0, # Exemplo
        "n_chars": len(linha[4]) if linha[4] else 0,
        "dataset_version": "v1"
    }

    try:

# 1. Monta o prompt enviando o texto real recuperado do banco (linha[4])
        prompt = f"""
        Analise o trecho do documento abaixo e extraia as informações de proposta conforme o schema solicitado.
        Se não houver proposta explícita, defina is_proposal como 'nao' e os demais campos como null.
        
        Texto do Chunk:
        {chunk_dict['text']}
        """

        # 2. Chama a LLM exigindo que a resposta siga rigorosamente o ProposalSchema
        response = client.models.generate_content(
            model='gemini-3.5-flash-lite',
            contents=prompt,
            config={
                'response_mime_type': 'application/json',
                'response_schema': ProposalSchema,
            },
        )

        # 3. Converte a resposta JSON gerada pela IA para o objeto Pydantic
        import json
        dados_llm = json.loads(response.text)
        proposta_obj = ProposalSchema(**dados_llm)

        # 4. Faz o "join" dos dados brutos do chunk com a proposta validada (OutputSchema)
        output_row = build_output_row(chunk_dict, proposta_obj)
        
        dados_processados.append(output_row.model_dump())
        exec_log["valid_count"] += 1
        # 3. Faz o "join" dos dados brutos do chunk com a proposta da IA (OutputSchema)
        output_row = build_output_row(chunk_dict, proposta_obj)
        
        dados_processados.append(output_row.model_dump())
        exec_log["valid_count"] += 1

    except Exception as e:
        # 4. Se der erro no JSON ou validação do Pydantic, registra sem quebrar o código (Passo 7)
        exec_log["invalid_count"] += 1
        exec_log["failures"].append({
            "chunk_id": chunk_dict["chunk_id"],
            "error_reason": str(e),
            "timestamp": datetime.now().isoformat()
        })

# log da execução
with open("ingestionSql/execution_log.json", "w", encoding="utf-8") as f:
    json.dump(exec_log, f, ensure_ascii=False, indent=4)

print(f"Processamento concluído! Válidas: {exec_log['valid_count']} | Falhas registradas: {exec_log['invalid_count']}")

# Salva os resultados estruturados em um arquivo JSON
with open("ingestionSql/propostas_extraidas.json", "w", encoding="utf-8") as f:
    json.dump(dados_processados, f, ensure_ascii=False, indent=4)

print("✅ Propostas salvas com sucesso em 'propostas_extraidas.json'!")