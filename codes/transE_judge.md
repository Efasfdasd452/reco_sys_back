2026-03-10 11:52:47,742 INFO     Loading entity and relation dictionaries...

2026-03-10 11:52:47,743 INFO     Model: TransE

2026-03-10 11:52:47,743 INFO     Data Path: ../data/algebra2005

2026-03-10 11:52:47,743 INFO     #entity: 1770

2026-03-10 11:52:47,743 INFO     #relation: 304

2026-03-10 11:52:47,743 INFO     Loading training triples...

2026-03-10 11:52:47,986 INFO     #train: 604962

2026-03-10 11:52:47,986 INFO     Initializing TransE model...

2026-03-10 11:52:48,001 INFO     Model Parameter Configuration:

2026-03-10 11:52:48,001 INFO     Parameter gamma: torch.Size([1]), require_grad = False

2026-03-10 11:52:48,001 INFO     Parameter embedding_range: torch.Size([1]), require_grad = False

2026-03-10 11:52:48,001 INFO     Parameter entity_embedding: torch.Size([1770, 1000]), require_grad = True

2026-03-10 11:52:48,001 INFO     Parameter relation_embedding: torch.Size([304, 1000]), require_grad = True

2026-03-10 11:52:49,563 INFO     Loading checkpoint models/algebra2005/TransE_adv...

2026-03-10 11:52:49,572 INFO     Evaluating on test set...

2026-03-10 11:52:49,622 INFO     #test: 150420

2026-03-10 11:54:40,216 INFO     Test MRR at step 29999: 0.076580

2026-03-10 11:54:40,217 INFO     Test Hits@1 at step 29999: 0.000000

2026-03-10 11:54:40,217 INFO     Test Hits@3 at step 29999: 0.140264

2026-03-10 11:54:40,217 INFO     Test Hits@10 at step 29999: 0.165999
