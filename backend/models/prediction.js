
import mongoose from "mongoose";

const predictionSchema = new mongoose.Schema({

    sensorData: {
        air_temperature: {
            type: Number,
            required: true
        },

        process_temperature: {
            type: Number,
            required: true
        },

        rotational_speed: {
            type: Number,
            required: true
        },

        torque: {
            type: Number,
            required: true
        },

        tool_wear: {
            type: Number,
            required: true
        }
    },

    failureProbability: {
        type: Number,
        required: true
    },

    prediction: {
        type: Number,
        enum: [0, 1],
        required: true
    },

    status: {
        type: String,
        required: true
    }

}, {
    timestamps: true
});

const Prediction = mongoose.model(
    "Prediction",
    predictionSchema
);

export default Prediction;
