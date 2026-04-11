from pathlib import Path
import csv


def extract_interactions(
    source_path: Path,
    destination_path: Path,
    *,
    delimiter: str = ",",
    behavior_type: str = "pv",
    max_users: int = 50_000,
) -> None:
    if not source_path.is_file():
        print(f"\n❌ Error: Input file '{source_path}' not found.")
        return

    user_mapping: dict[str, int] = {}
    item_mapping: dict[str, int] = {}
    next_user_id = 1
    next_item_id = 1

    try:
        with (
            source_path.open(mode="r", newline="", encoding="utf-8") as input_file,
            destination_path.open(mode="w", encoding="utf-8") as output_file,
        ):
            reader = csv.reader(input_file, delimiter=delimiter)

            for row_num, row in enumerate(reader, start=1):
                match row:
                    case [user_id, item_id, _, behavior, *_]:
                        user_id = user_id.strip()
                        item_id = item_id.strip()
                        behavior = behavior.strip()

                        if behavior != behavior_type:
                            continue

                        if user_id not in user_mapping:
                            if next_user_id > max_users:
                                print(
                                    f"\nReached maximum of {max_users:,} unique users. Stopping."
                                )
                                break

                            user_mapping[user_id] = next_user_id
                            print(f"Mapped user '{user_id}' → {next_user_id}")
                            next_user_id += 1

                        if item_id not in item_mapping:
                            item_mapping[item_id] = next_item_id
                            next_item_id += 1

                        mapped_user = user_mapping[user_id]
                        mapped_item = item_mapping[item_id]

                        output_file.write(f"{mapped_user} {mapped_item}\n")

                    case [*cells] if cells and any(cell.strip() for cell in cells):
                        print(
                            f"Warning (row {row_num}): "
                            f"Skipped due to insufficient columns: {row}"
                        )

        print("\n✅ Done!")
        print(f"   Output file   : {destination_path}")
        print(f"   Unique users : {len(user_mapping):,}")
        print(f"   Unique items : {len(item_mapping):,}")

    except PermissionError as exc:
        print(f"\n❌ Permission error: {exc}")
    except OSError as exc:
        print(f"\n❌ File I/O error: {exc}")
    except Exception as exc:
        print(f"\n❌ Unexpected error: {exc}")


if __name__ == "__main__":
    source_file = Path("data/UserBehavior.csv")
    destination_file = Path("data/dataset.txt")

    destination_file.parent.mkdir(parents=True, exist_ok=True)

    extract_interactions(
        source_path=source_file,
        destination_path=destination_file,
        behavior_filter="pv",
        max_users=50_000,
    )
