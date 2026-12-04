#pip install -r requirements.txt

#---------------------------- CONSULTA ATRAVÉS DE CÓDIGO------------------------

import psycopg2
import os
import itertools
from google import genai
api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

DB_URI = os.getenv("NEONTECH")

conn = psycopg2.connect(DB_URI)
cur = conn.cursor()

# Reseta a transação se o código falhou
conn.rollback()


#-------------------------LOCAL IMPUT------------------------------------------------

pergunta = input('Digite sua pergunta:')
#pergunta

#-------------------------LOCAL IMPUT------------------------------------------------


#---------------------------- CONSULTA TOPK(RAW) DAS PROPOSTAS-----------------------
resposta = client.models.embed_content(
    model="models/gemini-embedding-001",
    contents=pergunta
)

# converte a pergunta no vetor de busca
vetor_da_busca = resposta.embeddings[0].values

# Executa a busca no pgvector usando a distância de cosseno dos vetores e keyword
import re

# Remove pontuações (?, !, ., ,) para não dar erro de sintaxe no to_tsquery

pergunta_limpa = re.sub(r'[^\w\s]', '', pergunta).strip()

#----------------------------CÓDIGO DO INPUT SQL------------------------------------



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
#--------------------------------CÓDIGO DO INPUT SQL------------------------------------
import json
from datetime import datetime
from schema import ProposalSchema, build_output_row, RetrievalOutputContract, RelationClassificationSchema, EvidenceItem
#Recupera os resultados

resultados = cur.fetchall()

#for linha in resultados:
#    print(f"chunk_id: {linha[0]}")
#    print(f"Document_id: {linha[1]}")
#    print(f"Page: {linha[2]}")
#    print(f"Section: {linha[3]}")
#    print(f"Score RRF: {linha[5]:.4f}")
#    print("-" * 30)
resultslist = []

resultschema = RetrievalOutputContract(
    query_id="q_001",
    retrieval_strategy="hybrid_rrf",
    top_k=len(resultados),
    retrieved_chunk_ids=[linha[0] for linha in resultados],
    retrieval_scores=[linha[5] for linha in resultados]
)       
resultslist.append(resultschema.model_dump())

with open("ingestionSql/queries_extraidas.json", "w", encoding="utf-8") as f:
    json.dump(resultslist, f, ensure_ascii=False, indent=4)

#o log de execução
exec_log = {
    "run_id": "run_001",
    "model_id": "gpt-4o", # ou o modelo que estiver usando
    "prompt_version": "v0.1",
    "schema_version": "v0.1",
    "valid_count": 0,
    "invalid_count": 0,
    "failures": []
}

dados_processados = []

#------------------CRIACAO DO JSON DO PROPOSALS SCHEMA-------------------------------
#LOOP DE PROCESSAMENTO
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

# Monta o prompt enviando o texto real recuperado do raw
        prompt = f"""
        Analise o trecho do documento abaixo e extraia as informações de proposta conforme o schema solicitado.
        Se não houver proposta explícita, defina is_proposal como 'nao' e os demais campos como null.
        
        Texto do Chunk:
        {chunk_dict['text']}
        """

#Chama a LLM exigindo que a resposta siga rigorosamente o ProposalSchema
        response = client.models.generate_content(
            model='gemini-3.5-flash-lite',
            contents=prompt,
            config={
                'response_mime_type': 'application/json',
                'response_schema': ProposalSchema,
            },
        )

#Converte a resposta JSON gerada pela IA para o objeto Pydantic
        dados_llm = json.loads(response.text)
        proposta_obj = ProposalSchema(**dados_llm)

#Faz o "join" dos dados brutos do chunk com a proposta validada (OutputSchema)
        output_row = build_output_row(chunk_dict, proposta_obj)
        
        dados_processados.append(output_row.model_dump())
        exec_log["valid_count"] += 1


    except Exception as e:
#Se der erro no JSON ou validação do Pydantic, registra sem quebrar o código
        exec_log["invalid_count"] += 1
        exec_log["failures"].append({
            "chunk_id": chunk_dict["chunk_id"],
            "error_reason": str(e),
            "timestamp": datetime.now().isoformat()
        })

#log da execução
with open("ingestionSql/execution_log.json", "w", encoding="utf-8") as f:
    json.dump(exec_log, f, ensure_ascii=False, indent=4)

#json das propostas estruturadas pela LLM com o Schema
with open("ingestionSql/propostas_extraidas.json", "w", encoding="utf-8") as f:
    json.dump(dados_processados, f, ensure_ascii=False, indent=4)

print(f"Processamento concluído! Válidas: {exec_log['valid_count']} | Falhas registradas: {exec_log['invalid_count']}")


#------------------------ CHAMADA PARA RELACIONAR OS PARES-----------------------------------

chunks_list = []
for linha in resultados:
    chunks_list.append({
        "chunk_id": linha[0],
        "document_id": linha[1],
        "page": linha[2],
        "section": linha[3],
        "text": linha[4]
    })

# Gera todas as combinações de pares possíveis com itertools
pares_de_chunks = list(itertools.combinations(chunks_list, 2))

# logs para essa tarefa de relações
rel_log = {
    "run_id": "run_rel_001",
    "model_id": "gemini-3.5-flash-lite",
    "prompt_version": "v0.1",
    "schema_version": "v0.1",
    "valid_count": 0,
    "invalid_count": 0,
    "failures": []
}

relacoes_processadas = []

# Loop de análise de pares com o LLM e validação do Pydantic
for chunk_a, chunk_b in pares_de_chunks:
    try:
        prompt = f"""
        Analise a relação entre os dois trechos de documentos abaixo e classifique-os.
        Vocabulário permitido para o label: 'não relacionada', 'redundante', 'complementar', 'potencialmente incongruente', 'contraditória', 'indeterminada'.
        Forneça também as evidências rastreáveis (chunk_id, document_id, page) que sustentam sua conclusão.

        Trecho A (ID: {chunk_a['chunk_id']}, Página: {chunk_a['page']}):
        {chunk_a['text']}

        Trecho B (ID: {chunk_b['chunk_id']}, Página: {chunk_b['page']}):
        {chunk_b['text']}
        """

        response = client.models.generate_content(
            model='gemini-3.5-flash-lite',
            contents=prompt,
            config={
                'response_mime_type': 'application/json',
                'response_schema': RelationClassificationSchema,
            },
        )

        dados_classificacao = json.loads(response.text)
        
#Injeta os metadados de auditoria na resposta
        dados_classificacao["run_id"] = rel_log["run_id"]
        dados_classificacao["model_id"] = rel_log["model_id"]
        dados_classificacao["prompt_version"] = rel_log["prompt_version"]
        dados_classificacao["schema_version"] = rel_log["schema_version"]
        
#Validação rígida via Pydantic
        relacao_obj = RelationClassificationSchema(**dados_classificacao)
        
        relacoes_processadas.append(relacao_obj.model_dump())
        rel_log["valid_count"] += 1

    except Exception as e:
        rel_log["invalid_count"] += 1
        rel_log["failures"].append({
            "pair": [chunk_a['chunk_id'], chunk_b['chunk_id']],
            "error_reason": str(e),
            "timestamp": datetime.now().isoformat()
        })


#Salvando os resultados e os logs das relações

with open("ingestionSql/relacoes_extraidas.json", "w", encoding="utf-8") as f:
    json.dump(relacoes_processadas, f, ensure_ascii=False, indent=4)

with open("ingestionSql/execution_log_relacoes.json", "w", encoding="utf-8") as f:
    json.dump(rel_log, f, ensure_ascii=False, indent=4)

print(f"Análise de relações concluída! Válidas: {rel_log['valid_count']} | Falhas: {rel_log['invalid_count']}")