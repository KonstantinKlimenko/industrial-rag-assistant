import argparse
import json
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from industrial_rag_assistant.rag.loaders import load_pdf_pages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "data" / "processed" / "pdf_text_v1",
    )
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        raise ValueError("Входная папка не найдена")

    if args.output_dir.exists():
        raise FileExistsError(
            f"Папка результата уже существует: {args.output_dir}"
        )

    pdf_paths = sorted(args.input_dir.glob("*.pdf"))

    if not pdf_paths:
        raise ValueError("В папке нет PDF")

    prepared_pages = []
    report = []

    for path in pdf_paths:
        try:
            pages = load_pdf_pages(path)

            if not any(page.text.strip() for page in pages):
                report.append({
                    "source": path.name,
                    "status": "skipped_no_text",
                    "pages": len(pages),
                })

                print(f"Без текстового слоя, пропущен: {path.name}")
                continue

            prepared_pages.extend(pages)

            review_count = sum(
                page.needs_review
                for page in pages
            )

            report.append({
                "source": path.name,
                "status": "prepared",
                "pages": len(pages),
                "pages_needing_review": review_count,
            })

            print(
                f"{path.name}: {len(pages)} страниц, "
                f"проверить {review_count}"
            )

        except Exception as error:
            report.append({
                "source": path.name,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            })

            print(f"Ошибка: {path.name}: {error}")

    args.output_dir.mkdir(parents=True)

    with (args.output_dir / "pages.jsonl").open(
        "x",
        encoding="utf-8",
    ) as file:
        for page in prepared_pages:
            file.write(
                json.dumps(
                    page.model_dump(),
                    ensure_ascii=False,
                ) + "\n"
            )

    (args.output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nПодготовлено документов:", sum(
        item["status"] == "prepared" for item in report
    ))
    print("Сохранено страниц:", len(prepared_pages))
    print("Ошибок:", sum(
        item["status"] == "error" for item in report
    ))
    print("Результат:", args.output_dir)


if __name__ == "__main__":
    main()