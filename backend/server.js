
import express from "express";
import cors from "cors";
import dotenv from "dotenv";
import mongoose from "mongoose";

import Prediction from "./models/Prediction.js";

dotenv.config();

const app = express();

const PORT = process.env.PORT || 5000;
const ML_SERVICE_URL =
    process.env.ML_SERVICE_URL || "http://127.0.0.1:8000";

app.use(cors());
app.use(express.json());


// ------------------------------------
// Home route
// ------------------------------------

app.get("/", (req, res) => {
    res.json({
        message: "MaintainAI Express Backend is running"
    });
});


// ------------------------------------
// Health route
// ------------------------------------

app.get("/api/health", async (req, res) => {
    try {
        const response = await fetch(
            `${ML_SERVICE_URL}/health`
        );

        if (!response.ok) {
            throw new Error("ML service unavailable");
        }

        const mlHealth = await response.json();

        res.json({
            backend: "healthy",
            database:
                mongoose.connection.readyState === 1
                    ? "connected"
                    : "disconnected",
            ml_service: mlHealth
        });

    } catch (error) {
        res.status(503).json({
            backend: "healthy",
            database:
                mongoose.connection.readyState === 1
                    ? "connected"
                    : "disconnected",
            ml_service: "unavailable",
            error: error.message
        });
    }
});


// ------------------------------------
// Prediction route
// ------------------------------------

app.post("/api/predict", async (req, res) => {

    try {

        const {
            air_temperature,
            process_temperature,
            rotational_speed,
            torque,
            tool_wear
        } = req.body;

        const sensorValues = [
            air_temperature,
            process_temperature,
            rotational_speed,
            torque,
            tool_wear
        ];

        const valid = sensorValues.every(
            value =>
                typeof value === "number" &&
                Number.isFinite(value)
        );

        if (!valid) {
            return res.status(400).json({
                error: "All five sensor readings must be valid numbers"
            });
        }

        if (
            air_temperature <= 0 ||
            process_temperature <= 0 ||
            rotational_speed <= 0 ||
            torque < 0 ||
            tool_wear < 0
        ) {
            return res.status(400).json({
                error: "Invalid sensor readings"
            });
        }


        // Call Python ANN service

        const mlResponse = await fetch(
            `${ML_SERVICE_URL}/predict`,
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    air_temperature,
                    process_temperature,
                    rotational_speed,
                    torque,
                    tool_wear
                })
            }
        );

        const predictionResult = await mlResponse.json();

        if (!mlResponse.ok) {
            return res.status(502).json({
                error: "ML prediction failed",
                details: predictionResult
            });
        }


        // Save prediction in MongoDB

        const newPrediction = new Prediction({

            sensorData: {
                air_temperature,
                process_temperature,
                rotational_speed,
                torque,
                tool_wear
            },

            failureProbability:
                predictionResult.failure_probability,

            prediction:
                predictionResult.prediction,

            status:
                predictionResult.status

        });

        await newPrediction.save();


        // Return result

        res.status(201).json({
            success: true,
            message: "Prediction completed and saved",

            data: {
                ...predictionResult,
                prediction_id: newPrediction._id,
                created_at: newPrediction.createdAt
            }
        });

    } catch (error) {

        console.error("Prediction error:", error.message);

        res.status(500).json({
            success: false,
            error: "Unable to complete and save prediction"
        });
    }

});


// ------------------------------------
// Get prediction history
// ------------------------------------

app.get("/api/predictions", async (req, res) => {

    try {

        const predictions = await Prediction.find()
            .sort({ createdAt: -1 })
            .limit(100);

        res.json({
            success: true,
            count: predictions.length,
            data: predictions
        });

    } catch (error) {

        res.status(500).json({
            success: false,
            error: error.message
        });
    }

});


// ------------------------------------
// Start application after DB connects
// ------------------------------------

async function startServer() {

    try {

        await mongoose.connect(process.env.MONGODB_URI);

        console.log("MongoDB connected successfully!");

        app.listen(PORT, () => {
            console.log(
                `MaintainAI backend running on port ${PORT}`
            );
        });

    } catch (error) {

        console.error(
            "MongoDB connection failed:",
            error.message
        );

        process.exit(1);
    }

}

startServer();
