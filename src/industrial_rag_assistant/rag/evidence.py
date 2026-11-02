def build_evidence_records(sources: list[dict]) -> dict:
    records = {}

    for source_id, source in enumerate(sources, start=1):
        for paragraph_id, text in enumerate(
            source["text"].split("\n\n"),
            start=1,
        ):
            if not text.strip():
                continue

            evidence_id = f"s{source_id}_p{paragraph_id}"

            records[evidence_id] = {
                "text": text,
                "source_id": source_id,
                "document": source["source"],
                "chunk_index": source["chunk_index"],
                "page_number" : source.get("page_number"),
            }

    return records


def build_answer_result(
    question: str,
    model_output,
    records: dict,
) -> dict:
    errors = []
    status = None
    answer_text = None
    evidence_ids = []

    if not isinstance(model_output, dict):
        errors.append("Ответ модели должен быть JSON-объектом")
    else:
        status = model_output.get("status")
        answer_text = model_output.get("answer")
        evidence_ids = model_output.get("evidence_ids")

        if status not in {
            "answered",
            "insufficient",
            "needs_clarification",
        }:
            errors.append("Неизвестный status")

        if not isinstance(answer_text, str) or not answer_text.strip():
            errors.append("Нет текста ответа")

        if not isinstance(evidence_ids, list) or not all(
            isinstance(item, str) for item in evidence_ids
        ):
            errors.append("evidence_ids должен быть списком строк")
            evidence_ids = []
        else:
            if len(evidence_ids) > 3:
                errors.append("Допускается не более трёх подтверждений")

            if len(evidence_ids) != len(set(evidence_ids)):
                errors.append("Идентификаторы повторяются")

            unknown = [
                item
                for item in evidence_ids
                if item not in records
            ]

            if unknown:
                errors.append(
                    f"Неизвестные идентификаторы: {unknown}"
                )

        if status == "answered" and not evidence_ids:
            errors.append("Для answered нужны подтверждения")

    citations = []

    if not errors:
        for evidence_id in evidence_ids:
            record = records[evidence_id]

            citations.append({
                "evidence_id": evidence_id,
                "quote": record["text"],
                "source_id": record["source_id"],
                "document": record["document"],
                "chunk_index": record["chunk_index"],
                "page_number": record.get("page_number"),
            })

    return {
        "question": question,
        "technical_status": "failed" if errors else "passed",
        "semantic_status": "not_checked",
        "response_status": status,
        "answer": answer_text if not errors else None,
        "citations": citations,
        "errors": errors,
        "model_output": model_output,
    }