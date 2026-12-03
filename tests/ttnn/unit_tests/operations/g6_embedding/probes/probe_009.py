import ttnn

d = ttnn.open_device(device_id=0)
ttnn.close_device(d)
print("ok")
