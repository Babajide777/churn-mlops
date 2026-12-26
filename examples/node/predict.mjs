// Run the churn model in Node.js, with no Python and no API call.
//
//   cd examples/node && npm install && npm start
import { readFile } from "node:fs/promises";
import * as ort from "onnxruntime-node";

const models = new URL("../../models/", import.meta.url);
const metadata = JSON.parse(await readFile(new URL("metadata.json", models), "utf8"));
const session = await ort.InferenceSession.create(await readFile(new URL("model.onnx", models)));

const NUMBERS = new Set(["tenure", "MonthlyCharges"]);

/** Takes a customer with the training column names; returns the churn probability. */
export async function predict(customer) {
  const inputs = Object.fromEntries(
    metadata.features.map((name) => [
      name,
      NUMBERS.has(name)
        ? new ort.Tensor("float64", [customer[name]], [1, 1])
        : new ort.Tensor("string", [customer[name]], [1, 1]),
    ]),
  );
  const { probabilities } = await session.run(inputs, ["probabilities"]);
  return probabilities.data[1]; // [stays, churns]
}

const probability = await predict({
  tenure: 2,
  MonthlyCharges: 85.5,
  Partner: "No",
  Dependents: "No",
  PhoneService: "Yes",
  MultipleLines: "No",
  InternetService: "Fiber optic",
  OnlineSecurity: "No",
  OnlineBackup: "No",
  DeviceProtection: "No",
  TechSupport: "No",
  StreamingTV: "Yes",
  StreamingMovies: "Yes",
  Contract: "Month-to-month",
  PaperlessBilling: "Yes",
  PaymentMethod: "Electronic check",
});

console.log({ probability, flagged: probability >= metadata.threshold });
