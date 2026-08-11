package com.example.demo;

import com.fasterxml.jackson.databind.ObjectMapper;
import jakarta.annotation.PostConstruct;
import lombok.extern.slf4j.Slf4j;
import ml.dmlc.xgboost4j.java.Booster;
import ml.dmlc.xgboost4j.java.DMatrix;
import ml.dmlc.xgboost4j.java.XGBoost;
import ml.dmlc.xgboost4j.java.XGBoostError;
import org.springframework.stereotype.Component;

import java.io.InputStream;
import java.util.List;
import java.util.Map;

@Component
@Slf4j
public class FraudModel {

    private Booster booster;
    private List<String> featureOrder;

    @PostConstruct
    public void load() throws Exception {
        try (InputStream modelStream = getClass().getResourceAsStream("/models/fraud_model.json")) {
            if (modelStream == null) {
                throw new IllegalStateException("fraud_model.json not found on classpath under /models/");
            }
            booster = XGBoost.loadModel(modelStream);
        }
        try (InputStream schemaStream = getClass().getResourceAsStream("/models/feature_schema.json")) {
            if (schemaStream == null) {
                throw new IllegalStateException("feature_schema.json not found on classpath under /models/");
            }
            Map<String, Object> schema = new ObjectMapper().readValue(schemaStream, Map.class);
            featureOrder = (List<String>) schema.get("features");
        }
        log.info("Loaded fraud model with {} features", featureOrder.size());
    }

    public float score(Map<String, Object> features) throws XGBoostError {
        DMatrix dmatrix = toDMatrix(features);
        return booster.predict(dmatrix)[0][0];
    }

    public float[] shapContributions(Map<String, Object> features) throws XGBoostError {
        DMatrix dmatrix = toDMatrix(features);
        return booster.predictContrib(dmatrix, 0)[0];
    }

    public List<String> featureNames() {
        return featureOrder;
    }

    private DMatrix toDMatrix(Map<String, Object> features) throws XGBoostError {
        float[] row = new float[featureOrder.size()];
        for (int i = 0; i < featureOrder.size(); i++) {
            Object v = features.get(featureOrder.get(i));
            if (v == null) {
                row[i] = Float.NaN;
            } else if (v instanceof Number n) {
                row[i] = n.floatValue();
            } else {
                row[i] = Float.NaN;
            }
        }
        return new DMatrix(row, 1, featureOrder.size(), Float.NaN);
    }
}
