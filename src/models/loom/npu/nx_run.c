// gufo-nx-run ELF A B C: one NPU matrix multiply on packed bfp16 files.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iree/base/api.h"
#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/hal/api.h"
#include "iree/hal/slab_pool.h"
#include "iree/tooling/device_util.h"

#define TIMEOUT_MS 8000

static uint8_t* read_file(const char* path, size_t* out_length) {
  FILE* f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  const long length = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t* data = length > 0 ? (uint8_t*)malloc(length) : NULL;
  if (data && fread(data, 1, length, f) != (size_t)length) {
    free(data);
    data = NULL;
  }
  fclose(f);
  *out_length = data ? (size_t)length : 0;
  return data;
}

static iree_status_t run(const uint8_t* elf, size_t elf_length, uint8_t** data,
                         const size_t* length) {
  iree_hal_driver_t* driver = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_driver_registry_acquire_driver(
      iree_hal_available_driver_registry(), IREE_SV("xdna"), &driver));
  iree_host_size_t count = 0;
  iree_hal_device_info_t* infos = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_driver_query_available_devices(
      driver, IREE_SV("xdna"), iree_allocator_system(), &count, &infos));
  if (!count) return iree_make_status(IREE_STATUS_NOT_FOUND, "no NPU");
  iree_async_proactor_pool_t* proactors = NULL;
  IREE_RETURN_IF_ERROR(iree_async_proactor_pool_create(
      1, NULL, iree_async_proactor_pool_options_default(),
      iree_allocator_system(), &proactors));
  iree_hal_device_create_params_t params = iree_hal_device_create_params_default();
  params.proactor_pool = proactors;
  iree_string_pair_t columns = {IREE_SV("columns"), IREE_SV("8")};
  iree_hal_device_t* device = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_driver_create_device_by_path(
      driver, IREE_SV("xdna"), infos[0].path, 1, &columns, &params,
      iree_allocator_system(), &device));
  iree_hal_queue_t* queue = iree_hal_device_queue(device, 0, 0);
  const iree_hal_device_executable_spec_t* targets =
      iree_hal_device_spec_executables(iree_hal_device_spec(device));
  iree_hal_executable_load_params_t load;
  iree_hal_executable_load_params_initialize(&load);
  load.executable_data = iree_make_const_byte_span(elf, elf_length);
  iree_hal_executable_t* executable = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_executable_load(
      iree_hal_device_queue_family(device, 0), &targets->targets[0], &load,
      &executable));
  iree_hal_executable_function_t function;
  IREE_RETURN_IF_ERROR(iree_hal_executable_lookup_function_by_name(
      executable, IREE_SV("main:sequence"), &function));
  iree_async_frontier_tracker_t* tracker = NULL;
  IREE_RETURN_IF_ERROR(iree_async_frontier_tracker_create(
      iree_async_frontier_tracker_options_default(), iree_allocator_system(),
      &tracker));
  iree_hal_device_group_t* group = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_device_group_create_from_device(
      device, tracker, iree_allocator_system(), &group));
  const iree_hal_pool_family_access_t access = {
      .family = iree_hal_queue_family(queue),
      .usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE,
      .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_XDNA_SHIM_DMA};
  const iree_hal_pool_scope_t scope = {
      .family_count = 1,
      .families = &access,
      .host = {.access = IREE_HAL_MEMORY_ACCESS_ALL,
               .modes = IREE_HAL_MAPPING_MODE_SCOPED}};
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  iree_hal_pool_t* pool = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_slab_pool_create(
      group, scope, &options, iree_allocator_system(), &pool));
  iree_hal_buffer_t* buffers[3];
  iree_hal_buffer_ref_t bindings[3];
  for (int i = 0; i < 3; ++i) {
    IREE_RETURN_IF_ERROR(iree_hal_pool_allocate_buffer(
        pool, iree_hal_make_pool_reservation_request(length[i], 1),
        iree_infinite_timeout(), &buffers[i]));
    IREE_RETURN_IF_ERROR(
        iree_hal_buffer_map_write(buffers[i], 0, data[i], length[i]));
    bindings[i] = iree_hal_make_buffer_ref(buffers[i], 0, length[i]);
  }
  iree_hal_semaphore_t* done = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_semaphore_create(
      device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_NONE, &done));
  uint64_t value = 1;
  IREE_RETURN_IF_ERROR(iree_hal_queue_dispatch(
      queue, iree_hal_semaphore_list_empty(),
      (iree_hal_semaphore_list_t){1, &done, &value}, executable, function,
      iree_hal_make_static_dispatch_config(1, 1, 1),
      iree_const_byte_span_empty(),
      (iree_hal_buffer_ref_list_t){3, bindings}, NULL,
      IREE_HAL_DISPATCH_FLAG_NONE));
  IREE_RETURN_IF_ERROR(iree_hal_semaphore_wait(
      done, value, iree_make_timeout_ms(TIMEOUT_MS),
      IREE_ASYNC_WAIT_FLAG_NONE));
  return iree_hal_buffer_map_read(buffers[2], 0, data[2], length[2]);
}

int main(int argc, char** argv) {
  if (argc != 5) {
    fprintf(stderr, "usage: %s ELF A B C_OUT\n", argv[0]);
    return 2;
  }
  size_t elf_length = 0, length[3] = {0};
  uint8_t* elf = read_file(argv[1], &elf_length);
  uint8_t* data[3] = {read_file(argv[2], &length[0]),
                      read_file(argv[3], &length[1]), NULL};
  if (!elf || !data[0] || !data[1]) {
    fprintf(stderr, "cannot read inputs\n");
    return 1;
  }
  // C is M x N, A is M x K, B is K x N: the 3072x2048x1024 design.
  length[2] = length[0] / 2;
  data[2] = (uint8_t*)calloc(1, length[2]);
  iree_status_t status = run(elf, elf_length, data, length);
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_ignore(status);
    return 1;
  }
  FILE* f = fopen(argv[4], "wb");
  return f && fwrite(data[2], 1, length[2], f) == length[2] && !fclose(f) ? 0 : 1;
}
