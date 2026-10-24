SELECT subject, review_stage, passed_cells, reviewed_cells
FROM (
    VALUES
        ('math', 'Initial', 2, 5),
        ('math', 'Post-repair', 5, 5),
        ('science', 'Initial', 4, 5),
        ('science', 'Post-repair', 5, 5),
        ('english', 'Initial', 5, 5),
        ('english', 'Post-repair', 5, 5),
        ('social_studies', 'Initial', 4, 5),
        ('social_studies', 'Post-repair', 5, 5)
) AS review_summary(subject, review_stage, passed_cells, reviewed_cells);
