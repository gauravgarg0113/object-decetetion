import asyncio
import websockets
import joblib
import numpy as np
import pandas as pd
import os


_model_paths = ( "model.pkl",)
model = None
for p in _model_paths:
    if os.path.exists(p):
        model = joblib.load(p)
        print(f"Loaded model from {p}")
        break
if model is None:
    raise FileNotFoundError("No model file found. Put object_classifier.pkl or model.pkl next to this script.")


encoder = None
if os.path.exists("encoder.pkl"):
    try:
        encoder = joblib.load("encoder.pkl")
        print("Loaded encoder.pkl")
    except Exception:
        encoder = None

def predict_object(height, temperature):

    if height is not None and height > 3:
        height = height / 100.0

    # use DataFrame with named columns to match training
    sample = pd.DataFrame({"height": [height], "temp": [temperature]})

    # get class prediction
    try:
        pred = model.predict(sample)[0]
    except Exception:
        # fallback: convert to numpy array
        data = np.array([[height, temperature]])
        pred = model.predict(data)[0]

    # compute confidence if possible
    confidence = None
    try:
        probs = model.predict_proba(sample)[0]
        # If pred is a label from model.classes_, find index
        if hasattr(model, "classes_"):
            idx = int(np.where(model.classes_ == pred)[0][0])
            confidence = float(probs[idx])
        else:
            confidence = float(np.max(probs))
    except Exception:
        # no predict_proba available
        confidence = 1.0

    # convert prediction to human label
    if encoder is not None:
        try:
            label = encoder.inverse_transform([pred])[0]
        except Exception:
            label = str(pred)
    else:
        # if model.classes_ exists, pred is already label; otherwise stringify
        label = str(pred)

    return label, float(confidence)


async def handler(ws, path):
    print("ESP32 connected!")
    try:
        async for msg in ws:
            msg = msg.strip()
            print("Received:", msg)

            height = None
            temp = None

            try:
                lowered = msg.lower()

                # support "H:1.7 T:36.5" or "h:1.7,t:36.5"
                if ":" in msg and any(k in lowered for k in ("h:", "height", "t:", "temp", "temperature")):
                    parts = msg.replace(",", " ").split()
                    for p in parts:
                        if ":" in p:
                            k, v = p.split(":", 1)
                            k = k.strip().lower()
                            v = v.strip()
                            try:
                                if k.startswith("h"):
                                    height = float(v)
                                elif k.startswith("t"):
                                    temp = float(v)
                            except Exception:
                                pass

                # simple "height,temperature"
                elif "," in msg:
                    a, b = msg.split(",", 1)
                    try:
                        height = float(a.strip())
                        temp = float(b.strip())
                    except Exception:
                        pass

                # try JSON payload
                else:
                    import json
                    try:
                        obj = json.loads(msg)
                        if isinstance(obj, dict):
                            if "height" in obj: height = float(obj.get("height"))
                            if "h" in obj: height = float(obj.get("h"))
                            if "temperature" in obj: temp = float(obj.get("temperature"))
                            if "temp" in obj: temp = float(obj.get("temp"))
                            if "t" in obj: temp = float(obj.get("t"))
                    except Exception:
                        pass

                if height is not None and temp is not None:
                    label, conf = predict_object(height, temp)
                    print(f"Predicted: {label}  (height={height}, temp={temp}) conf={conf:.3f}")
                    # send label and confidence back (format: PRED:<label>|<confidence>)
                    await ws.send(f"PRED:{label}|{conf:.3f}")
                else:
                    err = "ERR:unable to parse height/temp"
                    print(err, "from message:", msg)
                    await ws.send(err)

            except Exception as e:
                print("Error processing message:", e)
                await ws.send(f"ERR:{str(e)}")

    except websockets.exceptions.ConnectionClosedOK:
        print("ESP32 disconnected cleanly")
    except Exception as e:
        print("Websocket connection error:", e)


async def main():
    print("Backend running on ws://0.0.0.0:8765")
    async with websockets.serve(handler, "0.0.0.0", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())