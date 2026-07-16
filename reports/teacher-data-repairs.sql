SELECT record_id, severity, defect, resolution
FROM (
    VALUES
        ('teacher-0006-none', 'Medium', 'Unsupported opening affirmation fabricated prior context.', 'Removed the affirmation; analogy and conversation now begin naturally.'),
        ('teacher-0011-relevant', 'High', 'Cookie analogy conflated half of an amount with the remainder after eating.', 'Reframed the comparison around the amount eaten as one half of four.'),
        ('teacher-0016-irrelevant', 'Medium', 'Claimed the student had already identified multiplication.', 'Started directly with the order-of-operations hint.'),
        ('teacher-0046-relevant', 'High', 'Said photosynthesis creates energy.', 'Corrected the explanation to conversion and storage of light energy.'),
        ('teacher-0091-relevant', 'High', 'Explicitly mentioned and quoted the study passage.', 'Used the fact silently and preserved incremental tutoring.')
) AS repairs(record_id, severity, defect, resolution);
