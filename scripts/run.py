import os
import argparse
from roboflow import Roboflow
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rf_api_key", default=os.getenv("ROBOFLOW_API_KEY"),
                   help="Roboflow API key (or set env ROBOFLOW_API_KEY)")
    p.add_argument("--workspace", default="zpqls306", help="Roboflow workspace slug from URL")
    p.add_argument("--project", default="dog-muzzle-ilhnx", help="Roboflow project slug from URL")
    p.add_argument("--version", type=int, default=3, help="Dataset version (from URL)")
    p.add_argument("--format", default="yolov8", help="Roboflow export format, обычно yolov8")
    p.add_argument("--model", default="model/weights/yolov8n.pt", help="Base weights: yolov8n.pt / yolov8s.pt / ...")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda", help='GPU id (e.g. "0") or "cpu"')
    p.add_argument("--project_dir", default="runs_dog_muzzle", help="куда складывать результаты")
    p.add_argument("--name", default="finetune_sec", help="имя прогона")
    p.add_argument("--patience", type=int, default=20)
    return p.parse_args()


def main():
    args = parse_args()

    if not args.rf_api_key:
        raise SystemExit(
            "Нет Roboflow API key. Укажи --rf_api_key или задай переменную окружения ROBOFLOW_API_KEY."
        )

    # 1) Скачиваем датасет (Roboflow version -> локальная папка с data.yaml)
    rf = Roboflow(api_key=args.rf_api_key)
    dataset = (
        rf.workspace(args.workspace)
        .project(args.project)
        .version(args.version)
        .download(args.format)
    )

    data_yaml = os.path.join(dataset.location, "data.yaml")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Не найден {data_yaml}. Проверь формат выгрузки (--format yolov8) и структуру папки.")

    print(f"[OK] Dataset downloaded to: {dataset.location}")
    print(f"[OK] data.yaml: {data_yaml}")

    model = YOLO(args.model)
    results_train = model.train(
        data=data_yaml,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        project=args.project_dir,
        name=args.name,
        pretrained=True,
        verbose=True,

        lr0=0.002,
        lrf=0.01,

        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.05,
        scale=0.3,
        shear=0.0,
        perspective=0.0,
        hsv_h=0.01,
        hsv_s=0.4,
        hsv_v=0.4,
        fliplr=0.5,
    )

    print("[OK] Training finished.", results_train)

    results_test = model.val(
        data=data_yaml,
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )

    print("[OK] Test metrics:", results_test)


    # export
    model.export(format="onnx")


    print("[DONE] Training finished.")


if __name__ == "__main__":
    main()
