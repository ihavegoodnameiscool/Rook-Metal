"""Metal's host encoder and single-copy pipeline with reference math and chunking."""
def execution(net,loss,small):
    import replay,staging
    return replay.ScaleDispatch(net,loss,small),staging.pipeline
