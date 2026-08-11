package com.example.demo;

import lombok.RequiredArgsConstructor;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;

import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;

@RestController
@RequiredArgsConstructor
public class ScoreController {

    private final FraudModel model;

    @PostMapping("/score")
    public ScoreResponse score(@RequestBody Map<String, Object> features) throws Exception {
        long start = System.nanoTime();
        float score = model.score(features);
        float[] shap = model.shapContributions(features);

        List<TopReason> topReasons = topContributors(shap, model.featureNames(), 3);
        long latencyMicros = (System.nanoTime() - start) / 1000;

        return new ScoreResponse(score, decision(score), topReasons, latencyMicros);
    }

    private String decision(float score) {
        if (score < 0.3f) return "APPROVE";
        if (score > 0.8f) return "DECLINE";
        return "REVIEW";
    }

    private List<TopReason> topContributors(float[] shap, List<String> names, int n) {
        // shap.length == names.size() + 1 (last entry is bias)
        return IntStream.range(0, names.size())
                .boxed()
                .sorted((a, b) -> Float.compare(shap[b], shap[a]))
                .limit(n)
                .map(i -> new TopReason(names.get(i), shap[i]))
                .toList();
    }

    public record ScoreResponse(float score, String decision, List<TopReason> topReasons, long latencyMicros) {}
    public record TopReason(String feature, float contribution) {}
}
