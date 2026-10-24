SELECT subject, scenario, initial_result, final_result, note
FROM (
    VALUES
        ('math', 'fresh_explanation', 'PASS', 'PASS', 'Clear explanation and correct trio grounding.'),
        ('math', 'helpful_analogy', 'FAIL', 'PASS', 'Removed fabricated opening affirmation.'),
        ('math', 'misconception_correction', 'FAIL', 'PASS', 'Corrected fraction analogy to represent the amount constituting one half.'),
        ('math', 'stuck_pushback', 'FAIL', 'PASS', 'Removed fabricated prior student work; retained one-step hint.'),
        ('math', 'topic_continuity', 'PASS', 'PASS', 'Continuity and grounding were intact.'),
        ('science', 'fresh_explanation', 'PASS', 'PASS', 'Accurate and focused.'),
        ('science', 'helpful_analogy', 'PASS', 'PASS', 'Useful circuit analogies.'),
        ('science', 'misconception_correction', 'PASS', 'PASS', 'Correctly distinguished mass and weight.'),
        ('science', 'stuck_pushback', 'PASS', 'PASS', 'Small procedural step without answer dumping.'),
        ('science', 'topic_continuity', 'FAIL', 'PASS', 'Replaced energy-creation framing with energy conversion.'),
        ('english', 'fresh_explanation', 'PASS', 'PASS', 'Minor context dependence around gerund usage; non-blocking.'),
        ('english', 'helpful_analogy', 'PASS', 'PASS', 'Title analogy slightly imprecise but useful and trainable.'),
        ('english', 'misconception_correction', 'PASS', 'PASS', 'Gentle, accurate correction.'),
        ('english', 'stuck_pushback', 'PASS', 'PASS', 'Compliant; one variant mildly repetitive.'),
        ('english', 'topic_continuity', 'PASS', 'PASS', 'Strong turn-to-turn continuity.'),
        ('social_studies', 'fresh_explanation', 'PASS', 'PASS', 'Correct constitution explanation and grounding.'),
        ('social_studies', 'helpful_analogy', 'PASS', 'PASS', 'Analogies are somewhat strained but not materially incorrect.'),
        ('social_studies', 'misconception_correction', 'PASS', 'PASS', 'Accurate minority-protection correction.'),
        ('social_studies', 'stuck_pushback', 'FAIL', 'PASS', 'Removed explicit passage references and retained a small next step.'),
        ('social_studies', 'topic_continuity', 'PASS', 'PASS', 'Civic-responsibility continuity remained intact.')
) AS cell_reviews(subject, scenario, initial_result, final_result, note);
